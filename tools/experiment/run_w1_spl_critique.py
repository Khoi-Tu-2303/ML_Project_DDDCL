"""Parallel deterministic runner for W1 Self-Paced Learning Critique (TN1-TN4).

Executes TN1, TN2, TN3, and TN4a/TN4b deterministically in float64 on CPU across
multiple worker processes (each pinned to 1 PyTorch thread for exact determinism),
writes structured CSVs, per-run JSON traces for W&B syncing, synthetic manifests,
and aggregated R1/R2/R3 summary tables.

Usage:
    python tools/experiment/run_w1_spl_critique.py --dry-run
    python tools/experiment/run_w1_spl_critique.py --experiments tn1 tn2 tn3 tn4 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "experiment"))

from dddcl.training.pace import update_lambda  # noqa: E402
from w1_spl_core import (  # noqa: E402
    bayes_noise_reference,
    build_condition_batches,
    compute_batch_order_divergence,
    create_f64_mlp,
    evaluate_batch_losses_f64,
    evaluate_full_f64,
    generate_tn3_dataset,
    generate_tn4_dataset,
    make_f64_batches,
    max_weight_diff,
    paired_ci,
    prepare_real_ddcl_problem,
    restore_training_state,
    run_alg2_epoch,
    set_full_determinism,
    snapshot_training_state,
    train_one_standard_epoch,
)


def _clean_float(val: float | None) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return float(val)


def _lambda_for_epoch(lambda_spec: Any, epoch_idx: int, common_cfg: dict[str, Any]) -> float:
    if str(lambda_spec) == "schedule":
        val = float(common_cfg["lambda_init"])
        lmax = float(common_cfg["lambda_max"])
        growth = float(common_cfg["lambda_growth"])
        for _ in range(epoch_idx):
            val = update_lambda(val, lambda_max=lmax, growth=growth)
        return val
    return float(lambda_spec)


def _save_run_record(records_dir: Path, run_id: str, record: dict[str, Any]) -> None:
    records_dir.mkdir(parents=True, exist_ok=True)
    (records_dir / f"{run_id}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Worker functions (top-level for Windows spawn pickling)
# ---------------------------------------------------------------------------

def _worker_tn1_seed(args: tuple[str, int, dict[str, Any], str]) -> list[dict[str, Any]]:
    ds, seed, cfg, out_dir_s = args
    out_dir = Path(out_dir_s)
    t_cfg = cfg["tn1"]
    common = cfg["common"]
    tol = float(cfg["decision_criteria"]["weight_match_tol"])
    data_cfg = ROOT / cfg["data_config"]
    splits_dir = out_dir / "splits"
    records_dir = out_dir / "run_records" / "tn1"

    # Resume shortcut if every (lambda, condition) record for this (ds, seed) already exists
    expected_ids = [
        (str(lam), cond, f"TN1-{ds}-lam{lam}-cond{cond}-s{seed}")
        for lam in t_cfg["lambdas"]
        for cond in t_cfg["conditions"]
    ]
    if all((records_dir / f"{rid}.json").is_file() for _, _, rid in expected_ids):
        cached_rows: list[dict[str, Any]] = []
        for lam_label, cond, rid in expected_ids:
            rec = json.loads((records_dir / f"{rid}.json").read_text(encoding="utf-8"))
            s = rec["summary"]
            cached_rows.append({
                "dataset": ds,
                "seed": seed,
                "lambda_spec": lam_label,
                "condition": cond,
                "max_weight_diff_vs_A": s["max_weight_diff_vs_A"],
                "max_weight_diff_vs_E1": s["max_weight_diff_vs_E1"] if cond == "E2" else float("nan"),
                "mean_accepted_ratio": s["mean_accepted_ratio"],
                "reintroduced_epochs": s["reintroduced_epochs"],
                "total_optimizer_steps": s["total_optimizer_steps"],
                "mean_kendall_tau": s.get("mean_kendall_tau", float("nan")),
                "run_id": rid,
            })
        return cached_rows

    batch_size = int(common["batch_size"])
    lr = float(common["learning_rate"])
    wd = float(common["weight_decay"])
    warmup_epochs = int(t_cfg["warmup_epochs"])
    eval_epochs = int(t_cfg["eval_epochs"])
    empty_policy = str(t_cfg["empty_easy_policy"])

    processed, base_batches, num_classes = prepare_real_ddcl_problem(
        dataset_id=ds,
        seed=seed,
        data_config_path=data_cfg,
        split_cfg=t_cfg["split"],
        bins_cfg=t_cfg["bins"],
        strategy=str(t_cfg["strategy"]),
        batch_size=batch_size,
        splits_dir=splits_dir,
    )

    set_full_determinism(seed)
    base_model = create_f64_mlp(
        input_dim=processed.X_train_scaled.shape[1],
        num_classes=num_classes,
        hidden_dims=t_cfg["hidden_dims"],
        activation=str(t_cfg["activation"]),
        seed=seed,
    )
    base_opt = optim.Adam(base_model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(warmup_epochs):
        train_one_standard_epoch(base_model, base_opt, base_batches)
    warmup_snap = snapshot_training_state(base_model, base_opt)

    rows: list[dict[str, Any]] = []
    for lam_spec in t_cfg["lambdas"]:
        lam_label = str(lam_spec)
        ref_states_A: list[dict[str, torch.Tensor]] = []
        ref_states_E1: list[dict[str, torch.Tensor]] = []

        for cond in t_cfg["conditions"]:
            cond_batches = build_condition_batches(
                base_batches,
                processed.X_train_scaled,
                processed.y_train,
                processed.train_ids,
                condition=cond,
                batch_size=batch_size,
                seed=seed,
            )
            sort_batches = cond not in ("E1", "E2")

            set_full_determinism(seed)
            model = create_f64_mlp(
                input_dim=processed.X_train_scaled.shape[1],
                num_classes=num_classes,
                hidden_dims=t_cfg["hidden_dims"],
                activation=str(t_cfg["activation"]),
                seed=seed,
            )
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
            restore_training_state(model, optimizer, warmup_snap)

            max_diff_A = 0.0
            max_diff_E1 = 0.0
            total_steps = 0
            reintro_epochs = 0
            accepted_ratios: list[float] = []
            ktau_vals: list[float] = []
            history: list[dict[str, Any]] = []

            for ep in range(eval_epochs):
                lam_val = _lambda_for_epoch(lam_spec, ep, common)
                res = run_alg2_epoch(
                    model=model,
                    optimizer=optimizer,
                    batches=cond_batches,
                    lambda_val=lam_val,
                    epoch=ep,
                    sort_batches=sort_batches,
                    empty_easy_policy=empty_policy,
                )
                total_steps += res.optimizer_steps
                if res.reintroduced_hard:
                    reintro_epochs += 1
                accepted_ratios.append(res.accepted_ratio)
                if res.kendall_tau is not None:
                    ktau_vals.append(res.kendall_tau)

                cur_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if cond == "A":
                    ref_states_A.append(cur_state)
                    ep_diff_A = 0.0
                else:
                    ep_diff_A = max_weight_diff(cur_state, ref_states_A[ep])
                    max_diff_A = max(max_diff_A, ep_diff_A)

                ep_diff_E1: float | None = None
                if cond == "E1":
                    ref_states_E1.append(cur_state)
                    ep_diff_E1 = 0.0
                elif cond == "E2":
                    ep_diff_E1 = max_weight_diff(cur_state, ref_states_E1[ep])
                    max_diff_E1 = max(max_diff_E1, ep_diff_E1)

                step_d: dict[str, Any] = {
                    "epoch": ep + 1,
                    "lambda": lam_val,
                    "accepted_ratio": res.accepted_ratio,
                    "optimizer_steps": res.optimizer_steps,
                    "reintroduced_hard": int(res.reintroduced_hard),
                    "mean_loss_before": res.mean_loss_before,
                    "weight_diff_vs_A": ep_diff_A,
                }
                if res.kendall_tau is not None:
                    step_d["kendall_tau"] = res.kendall_tau
                if ep_diff_E1 is not None:
                    step_d["weight_diff_vs_E1"] = ep_diff_E1
                history.append(step_d)

            run_id = f"TN1-{ds}-lam{lam_label}-cond{cond}-s{seed}"
            mean_acc_ratio = float(np.mean(accepted_ratios))
            mean_ktau = float(np.mean(ktau_vals)) if ktau_vals else float("nan")

            summary = {
                "max_weight_diff_vs_A": max_diff_A,
                "max_weight_diff_vs_E1": max_diff_E1 if cond == "E2" else 0.0,
                "mean_accepted_ratio": mean_acc_ratio,
                "reintroduced_epochs": reintro_epochs,
                "total_optimizer_steps": total_steps,
                "matches_A_within_tol": bool(max_diff_A <= tol),
            }
            if not math.isnan(mean_ktau):
                summary["mean_kendall_tau"] = mean_ktau

            _save_run_record(records_dir, run_id, {
                "run_id": run_id,
                "tags": [*cfg["tracking"]["tags"], "tn1", ds, f"cond:{cond}", f"lam:{lam_label}"],
                "config": {
                    "experiment": "TN1",
                    "dataset_id": ds,
                    "strategy": t_cfg["strategy"],
                    "seed": seed,
                    "lambda_spec": lam_label,
                    "condition": cond,
                    "sort_batches": sort_batches,
                    "warmup_epochs": warmup_epochs,
                    "eval_epochs": eval_epochs,
                    "batch_size": batch_size,
                    "empty_easy_policy": empty_policy,
                    "dtype": common["dtype"],
                },
                "summary": summary,
                "history": history,
            })

            rows.append({
                "dataset": ds,
                "seed": seed,
                "lambda_spec": lam_label,
                "condition": cond,
                "max_weight_diff_vs_A": max_diff_A,
                "max_weight_diff_vs_E1": max_diff_E1 if cond == "E2" else float("nan"),
                "mean_accepted_ratio": mean_acc_ratio,
                "reintroduced_epochs": reintro_epochs,
                "total_optimizer_steps": total_steps,
                "mean_kendall_tau": mean_ktau,
                "run_id": run_id,
            })
    return rows


def _worker_tn2_seed(args: tuple[str, int, dict[str, Any], str]) -> list[dict[str, Any]]:
    ds, seed, cfg, out_dir_s = args
    out_dir = Path(out_dir_s)
    t_cfg = cfg["tn2"]
    common = cfg["common"]
    data_cfg = ROOT / cfg["data_config"]
    splits_dir = out_dir / "splits"
    records_dir = out_dir / "run_records" / "tn2"

    expected_ids = [(cond, f"TN2-{ds}-cond{cond}-s{seed}") for cond in t_cfg["conditions"]]
    if all((records_dir / f"{rid}.json").is_file() for _, rid in expected_ids):
        cached_rows: list[dict[str, Any]] = []
        for cond, rid in expected_ids:
            rec = json.loads((records_dir / f"{rid}.json").read_text(encoding="utf-8"))
            cached_rows.append({"dataset": ds, "seed": seed, "condition": cond, **rec["summary"], "run_id": rid})
        return cached_rows

    batch_size = int(common["batch_size"])
    lr = float(common["learning_rate"])
    wd = float(common["weight_decay"])
    warmup_epochs = int(t_cfg["warmup_epochs"])
    eval_epochs = int(t_cfg["eval_epochs"])
    empty_policy = str(t_cfg["empty_easy_policy"])
    lam_mode = str(t_cfg["lambda_mode"])

    processed, base_batches, num_classes = prepare_real_ddcl_problem(
        dataset_id=ds,
        seed=seed,
        data_config_path=data_cfg,
        split_cfg=t_cfg["split"],
        bins_cfg=t_cfg["bins"],
        strategy=str(t_cfg["strategy"]),
        batch_size=batch_size,
        splits_dir=splits_dir,
    )

    set_full_determinism(seed)
    base_model = create_f64_mlp(
        input_dim=processed.X_train_scaled.shape[1],
        num_classes=num_classes,
        hidden_dims=t_cfg["hidden_dims"],
        activation=str(t_cfg["activation"]),
        seed=seed,
    )
    base_opt = optim.Adam(base_model.parameters(), lr=lr, weight_decay=wd)
    warmup_steps = 0
    for _ in range(warmup_epochs):
        _, st = train_one_standard_epoch(base_model, base_opt, base_batches)
        warmup_steps += st
    warmup_snap = snapshot_training_state(base_model, base_opt)

    rows: list[dict[str, Any]] = []
    for cond in t_cfg["conditions"]:
        cond_batches = build_condition_batches(
            base_batches,
            processed.X_train_scaled,
            processed.y_train,
            processed.train_ids,
            condition=cond,
            batch_size=batch_size,
            seed=seed,
        )
        sort_batches = cond not in ("E1", "E2")

        set_full_determinism(seed)
        model = create_f64_mlp(
            input_dim=processed.X_train_scaled.shape[1],
            num_classes=num_classes,
            hidden_dims=t_cfg["hidden_dims"],
            activation=str(t_cfg["activation"]),
            seed=seed,
        )
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        restore_training_state(model, optimizer, warmup_snap)

        total_steps = warmup_steps
        accepted_ratios: list[float] = []
        history: list[dict[str, Any]] = []

        for ep in range(eval_epochs):
            lam_val = _lambda_for_epoch(lam_mode, ep, common)
            res = run_alg2_epoch(
                model=model,
                optimizer=optimizer,
                batches=cond_batches,
                lambda_val=lam_val,
                epoch=ep,
                sort_batches=sort_batches,
                empty_easy_policy=empty_policy,
            )
            total_steps += res.optimizer_steps
            accepted_ratios.append(res.accepted_ratio)
            if ep == 0 or (ep + 1) % 10 == 0 or ep == eval_epochs - 1:
                history.append({
                    "epoch": warmup_epochs + ep + 1,
                    "lambda": lam_val,
                    "accepted_ratio": res.accepted_ratio,
                    "mean_loss_before": res.mean_loss_before,
                    "total_optimizer_steps": total_steps,
                })

        test_loss, test_m = evaluate_full_f64(
            model, processed.X_test_scaled, processed.y_test, num_classes=num_classes
        )
        recalls = test_m["per_class_recall"]
        run_id = f"TN2-{ds}-cond{cond}-s{seed}"
        summary = {
            "test_accuracy": float(test_m["accuracy"]),
            "test_macro_f1": float(test_m["macro_f1"]),
            "test_balanced_accuracy": float(test_m["balanced_accuracy"]),
            "test_loss": float(test_loss),
            "test_recall_class_0": float(recalls.get(0, recalls.get("0", 0.0))),
            "test_recall_class_1": float(recalls.get(1, recalls.get("1", 0.0))),
            "total_optimizer_steps": total_steps,
            "mean_accepted_ratio": float(np.mean(accepted_ratios)),
        }
        _save_run_record(records_dir, run_id, {
            "run_id": run_id,
            "tags": [*cfg["tracking"]["tags"], "tn2", ds, f"cond:{cond}"],
            "config": {
                "experiment": "TN2",
                "dataset_id": ds,
                "strategy": t_cfg["strategy"],
                "seed": seed,
                "condition": cond,
                "sort_batches": sort_batches,
                "lambda_mode": lam_mode,
                "warmup_epochs": warmup_epochs,
                "eval_epochs": eval_epochs,
                "total_epochs": warmup_epochs + eval_epochs,
                "batch_size": batch_size,
                "empty_easy_policy": empty_policy,
                "dtype": common["dtype"],
            },
            "summary": summary,
            "history": history,
        })

        rows.append({
            "dataset": ds,
            "seed": seed,
            "condition": cond,
            **summary,
            "run_id": run_id,
        })
    return rows


def _worker_tn3_rho(args: tuple[float, dict[str, Any], str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rho, cfg, out_dir_s = args
    out_dir = Path(out_dir_s)
    t_cfg = cfg["tn3"]
    common = cfg["common"]
    records_dir = out_dir / "run_records" / "tn3"

    batch_size = int(common["batch_size"])
    lr = float(common["learning_rate"])
    wd = float(common["weight_decay"])
    epochs = int(t_cfg["epochs"])
    thresholds = [float(x) for x in t_cfg["thresholds"]]

    X_tr, y_tr, X_ev, y_ev, sha = generate_tn3_dataset(
        rho=rho,
        n_train=int(t_cfg["n_train"]),
        n_eval=int(t_cfg["n_eval"]),
        dim=int(t_cfg["dim"]),
        data_seed=int(t_cfg["data_seed"]),
    )
    h_rho, ref_04 = bayes_noise_reference(rho, 0.4, batch_size=batch_size)
    _, ref_06 = bayes_noise_reference(rho, 0.6, batch_size=batch_size)
    meta = {
        "rho": rho,
        "n_train": int(t_cfg["n_train"]),
        "n_eval": int(t_cfg["n_eval"]),
        "dim": int(t_cfg["dim"]),
        "data_seed": int(t_cfg["data_seed"]),
        "sha256": sha,
        "entropy_floor": h_rho,
        "bayes_accept_04": ref_04,
        "bayes_accept_06": ref_06,
    }

    tr_ids = [f"tr_{i}" for i in range(len(y_tr))]
    ev_ids = [f"ev_{i}" for i in range(len(y_ev))]
    tr_batches = make_f64_batches(X_tr, y_tr, tr_ids, tr_ids, batch_size=batch_size)
    ev_batches = make_f64_batches(X_ev, y_ev, ev_ids, ev_ids, batch_size=batch_size)

    rows: list[dict[str, Any]] = []
    for seed in t_cfg["seeds"]:
        set_full_determinism(seed)
        model = create_f64_mlp(
            input_dim=int(t_cfg["dim"]),
            num_classes=2,
            hidden_dims=t_cfg["hidden_dims"],
            activation=str(t_cfg["activation"]),
            seed=seed,
        )
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

        first_ep_ev = {th: -1 for th in thresholds}
        last_tr_acc = {th: 0.0 for th in thresholds}
        last_ev_acc = {th: 0.0 for th in thresholds}
        last_tr_loss = float("nan")
        last_ev_loss = float("nan")
        last_ev_accuracy = float("nan")
        history: list[dict[str, Any]] = []

        for ep in range(epochs):
            train_one_standard_epoch(model, optimizer, tr_batches)
            tr_losses = evaluate_batch_losses_f64(model, tr_batches)
            ev_losses = evaluate_batch_losses_f64(model, ev_batches)
            last_tr_loss = float(np.mean(tr_losses))
            last_ev_loss = float(np.mean(ev_losses))

            step_d: dict[str, Any] = {
                "epoch": ep + 1,
                "train_mean_batch_loss": last_tr_loss,
                "eval_mean_batch_loss": last_ev_loss,
            }
            for th in thresholds:
                r_tr = float(np.mean([lb < th for lb in tr_losses]))
                r_ev = float(np.mean([lb < th for lb in ev_losses]))
                last_tr_acc[th] = r_tr
                last_ev_acc[th] = r_ev
                if first_ep_ev[th] == -1 and r_ev > 0.0:
                    first_ep_ev[th] = ep + 1
                tk = f"{th:.1f}".replace(".", "")
                step_d[f"train_accept_{tk}"] = r_tr
                step_d[f"eval_accept_{tk}"] = r_ev

            if ep == epochs - 1:
                _, ev_m = evaluate_full_f64(model, X_ev, y_ev, num_classes=2)
                last_ev_accuracy = float(ev_m["accuracy"])
                step_d["eval_accuracy"] = last_ev_accuracy
            history.append(step_d)

        run_id = f"TN3-rho{rho:.2f}-s{seed}"
        summary = {
            "train_accept_04": last_tr_acc[0.4],
            "eval_accept_04": last_ev_acc[0.4],
            "train_accept_06": last_tr_acc[0.6],
            "eval_accept_06": last_ev_acc[0.6],
            "first_accept_epoch_eval_04": first_ep_ev[0.4],
            "first_accept_epoch_eval_06": first_ep_ev[0.6],
            "train_mean_loss": last_tr_loss,
            "eval_mean_loss": last_ev_loss,
            "eval_accuracy": last_ev_accuracy,
            "entropy_floor": h_rho,
            "bayes_accept_04": ref_04,
            "bayes_accept_06": ref_06,
        }
        _save_run_record(records_dir, run_id, {
            "run_id": run_id,
            "tags": [*cfg["tracking"]["tags"], "tn3", f"rho:{rho:.2f}"],
            "config": {
                "experiment": "TN3",
                "rho": rho,
                "seed": seed,
                "n_train": int(t_cfg["n_train"]),
                "n_eval": int(t_cfg["n_eval"]),
                "dim": int(t_cfg["dim"]),
                "hidden_dims": list(t_cfg["hidden_dims"]),
                "epochs": epochs,
                "batch_size": batch_size,
                "dataset_sha256": sha,
                "dtype": common["dtype"],
            },
            "summary": summary,
            "history": history,
        })
        rows.append({"rho": rho, "seed": seed, **summary, "run_id": run_id})
    return rows, meta


def _worker_tn4_k(args: tuple[int, dict[str, Any], str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    k_classes, cfg, out_dir_s = args
    out_dir = Path(out_dir_s)
    t_cfg = cfg["tn4"]
    common = cfg["common"]
    records_dir_a = out_dir / "run_records" / "tn4a"
    records_dir_b = out_dir / "run_records" / "tn4b"

    batch_size = int(common["batch_size"])
    lr = float(common["learning_rate"])
    wd = float(common["weight_decay"])
    thresholds = [float(x) for x in t_cfg["thresholds"]]

    X_tr, y_tr, X_ev, y_ev, sha = generate_tn4_dataset(
        k_classes=k_classes,
        n_train=int(t_cfg["n_train"]),
        n_eval=int(t_cfg["n_eval"]),
        dim=int(t_cfg["dim"]),
        class_sep=float(t_cfg["class_sep"]),
        data_seed=int(t_cfg["data_seed"]),
    )
    meta = {
        "k_classes": k_classes,
        "n_train": int(t_cfg["n_train"]),
        "n_eval": int(t_cfg["n_eval"]),
        "dim": int(t_cfg["dim"]),
        "class_sep": float(t_cfg["class_sep"]),
        "data_seed": int(t_cfg["data_seed"]),
        "sha256": sha,
        "ln_K": math.log(k_classes),
    }

    tr_ids = [f"tr_{i}" for i in range(len(y_tr))]
    ev_ids = [f"ev_{i}" for i in range(len(y_ev))]
    tr_batches = make_f64_batches(X_tr, y_tr, tr_ids, tr_ids, batch_size=batch_size)
    ev_batches = make_f64_batches(X_ev, y_ev, ev_ids, ev_ids, batch_size=batch_size)

    rows_a: list[dict[str, Any]] = []
    epochs_a = int(t_cfg["tn4a_epochs"])
    for seed in t_cfg["seeds"]:
        set_full_determinism(seed)
        model = create_f64_mlp(
            input_dim=int(t_cfg["dim"]),
            num_classes=k_classes,
            hidden_dims=t_cfg["hidden_dims"],
            activation=str(t_cfg["activation"]),
            seed=seed,
            force_multiclass_head=True,
        )
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

        init_mean_loss = float(np.mean(evaluate_batch_losses_f64(model, tr_batches)))
        first_ep_tr = {th: -1 for th in thresholds}
        first_ep_ev = {th: -1 for th in thresholds}
        ep1_ev_accept = {th: 0.0 for th in thresholds}
        last_tr_accept = {th: 0.0 for th in thresholds}
        last_ev_accept = {th: 0.0 for th in thresholds}
        last_tr_loss = float("nan")
        last_ev_loss = float("nan")
        last_ev_acc = float("nan")
        history: list[dict[str, Any]] = []

        for ep in range(epochs_a):
            train_one_standard_epoch(model, optimizer, tr_batches)
            tr_l = evaluate_batch_losses_f64(model, tr_batches)
            ev_l = evaluate_batch_losses_f64(model, ev_batches)
            last_tr_loss = float(np.mean(tr_l))
            last_ev_loss = float(np.mean(ev_l))
            step_d: dict[str, Any] = {
                "epoch": ep + 1,
                "train_mean_batch_loss": last_tr_loss,
                "eval_mean_batch_loss": last_ev_loss,
            }
            for th in thresholds:
                r_tr = float(np.mean([lb < th for lb in tr_l]))
                r_ev = float(np.mean([lb < th for lb in ev_l]))
                last_tr_accept[th] = r_tr
                last_ev_accept[th] = r_ev
                if ep == 0:
                    ep1_ev_accept[th] = r_ev
                if first_ep_tr[th] == -1 and r_tr > 0.0:
                    first_ep_tr[th] = ep + 1
                if first_ep_ev[th] == -1 and r_ev > 0.0:
                    first_ep_ev[th] = ep + 1
                tk = f"{th:.1f}".replace(".", "")
                step_d[f"train_accept_{tk}"] = r_tr
                step_d[f"eval_accept_{tk}"] = r_ev

            if ep == epochs_a - 1:
                _, ev_m = evaluate_full_f64(model, X_ev, y_ev, num_classes=k_classes)
                last_ev_acc = float(ev_m["accuracy"])
                step_d["eval_accuracy"] = last_ev_acc
            history.append(step_d)

        run_id = f"TN4a-K{k_classes}-s{seed}"
        summary_a = {
            "ln_K": math.log(k_classes),
            "init_mean_batch_loss": init_mean_loss,
            "ep1_eval_accept_04": ep1_ev_accept[0.4],
            "ep1_eval_accept_06": ep1_ev_accept[0.6],
            "train_accept_04": last_tr_accept[0.4],
            "eval_accept_04": last_ev_accept[0.4],
            "train_accept_06": last_tr_accept[0.6],
            "eval_accept_06": last_ev_accept[0.6],
            "first_accept_epoch_train_04": first_ep_tr[0.4],
            "first_accept_epoch_eval_04": first_ep_ev[0.4],
            "first_accept_epoch_train_06": first_ep_tr[0.6],
            "first_accept_epoch_eval_06": first_ep_ev[0.6],
            "train_mean_loss": last_tr_loss,
            "eval_mean_loss": last_ev_loss,
            "eval_accuracy": last_ev_acc,
        }
        _save_run_record(records_dir_a, run_id, {
            "run_id": run_id,
            "tags": [*cfg["tracking"]["tags"], "tn4a", f"K:{k_classes}"],
            "config": {
                "experiment": "TN4a",
                "k_classes": k_classes,
                "seed": seed,
                "n_train": int(t_cfg["n_train"]),
                "n_eval": int(t_cfg["n_eval"]),
                "dim": int(t_cfg["dim"]),
                "hidden_dims": list(t_cfg["hidden_dims"]),
                "epochs": epochs_a,
                "batch_size": batch_size,
                "dataset_sha256": sha,
                "dtype": common["dtype"],
            },
            "summary": summary_a,
            "history": history,
        })
        rows_a.append({"k_classes": k_classes, "seed": seed, **summary_a, "run_id": run_id})

    rows_b: list[dict[str, Any]] = []
    epochs_b = int(t_cfg["tn4b_epochs"])
    for policy in t_cfg["tn4b_policies"]:
        for seed in t_cfg["seeds"]:
            set_full_determinism(seed)
            model = create_f64_mlp(
                input_dim=int(t_cfg["dim"]),
                num_classes=k_classes,
                hidden_dims=t_cfg["hidden_dims"],
                activation=str(t_cfg["activation"]),
                seed=seed,
                force_multiclass_head=True,
            )
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

            total_steps = 0
            init_loss = float("nan")
            ep0_n_easy = -1
            ep0_steps = -1
            final_loss = float("nan")
            history_b: list[dict[str, Any]] = []

            for ep in range(epochs_b):
                lam_val = _lambda_for_epoch("schedule", ep, common)
                res = run_alg2_epoch(
                    model=model,
                    optimizer=optimizer,
                    batches=tr_batches,
                    lambda_val=lam_val,
                    epoch=ep,
                    sort_batches=True,
                    empty_easy_policy=policy,
                )
                if ep == 0:
                    init_loss = res.mean_loss_before
                    ep0_n_easy = res.n_easy
                    ep0_steps = res.optimizer_steps
                total_steps += res.optimizer_steps
                final_loss = res.mean_loss_before
                history_b.append({
                    "epoch": ep + 1,
                    "lambda": lam_val,
                    "n_easy": res.n_easy,
                    "accepted_ratio": res.accepted_ratio,
                    "optimizer_steps": res.optimizer_steps,
                    "mean_loss_before": res.mean_loss_before,
                    "empty_easy_triggered": int(res.empty_easy_triggered),
                })

            ev_loss, ev_m = evaluate_full_f64(model, X_ev, y_ev, num_classes=k_classes)
            run_id = f"TN4b-K{k_classes}-{policy}-s{seed}"
            summary_b = {
                "ln_K": math.log(k_classes),
                "init_mean_batch_loss": init_loss,
                "ep0_n_easy": ep0_n_easy,
                "ep0_optimizer_steps": ep0_steps,
                "total_optimizer_steps": total_steps,
                "final_train_mean_loss": final_loss,
                "eval_loss": float(ev_loss),
                "eval_accuracy": float(ev_m["accuracy"]),
            }
            _save_run_record(records_dir_b, run_id, {
                "run_id": run_id,
                "tags": [*cfg["tracking"]["tags"], "tn4b", f"K:{k_classes}", f"policy:{policy}"],
                "config": {
                    "experiment": "TN4b",
                    "k_classes": k_classes,
                    "empty_easy_policy": policy,
                    "seed": seed,
                    "epochs": epochs_b,
                    "batch_size": batch_size,
                    "lambda_init": common["lambda_init"],
                    "lambda_max": common["lambda_max"],
                    "lambda_growth": common["lambda_growth"],
                    "dataset_sha256": sha,
                    "dtype": common["dtype"],
                },
                "summary": summary_b,
                "history": history_b,
            })
            rows_b.append({"k_classes": k_classes, "policy": policy, "seed": seed, **summary_b, "run_id": run_id})

    return rows_a, rows_b, meta


def _worker_tn1b_seed(args: tuple[str, str, int, dict[str, Any], str]) -> list[dict[str, Any]]:
    """TN1b: Measure rank divergence between true DDCL batch order and SPL loss-sorted order after 10-epoch warm-up."""
    ds, strategy, seed, cfg, out_dir_s = args
    out_dir = Path(out_dir_s)
    t_cfg = cfg["tn1b"]
    common = cfg["common"]
    data_cfg = ROOT / cfg["data_config"]
    splits_dir = out_dir / "splits"
    records_dir = out_dir / "run_records" / "tn1b"

    expected = [
        (str(lam), f"TN1b-{ds}-{strategy}-lam{lam}-s{seed}")
        for lam in t_cfg["lambdas"]
    ]
    if all((records_dir / f"{rid}.json").is_file() for _, rid in expected):
        cached: list[dict[str, Any]] = []
        for lam_label, rid in expected:
            rec = json.loads((records_dir / f"{rid}.json").read_text(encoding="utf-8"))
            cached.append({"dataset": ds, "strategy": strategy, "seed": seed, "lambda_spec": lam_label, **rec["summary"], "run_id": rid})
        return cached

    batch_size = int(common["batch_size"])
    lr = float(common["learning_rate"])
    wd = float(common["weight_decay"])
    warmup_epochs = int(t_cfg["warmup_epochs"])
    eval_epochs = int(t_cfg["eval_epochs"])
    empty_policy = str(t_cfg["empty_easy_policy"])

    processed, base_batches, num_classes = prepare_real_ddcl_problem(
        dataset_id=ds,
        seed=seed,
        data_config_path=data_cfg,
        split_cfg=t_cfg["split"],
        bins_cfg=t_cfg["bins"],
        strategy=strategy,
        batch_size=batch_size,
        splits_dir=splits_dir,
    )
    rev_batches = list(reversed(base_batches))

    set_full_determinism(seed)
    base_model = create_f64_mlp(
        input_dim=processed.X_train_scaled.shape[1],
        num_classes=num_classes,
        hidden_dims=t_cfg["hidden_dims"],
        activation=str(t_cfg["activation"]),
        seed=seed,
    )
    base_opt = optim.Adam(base_model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(warmup_epochs):
        train_one_standard_epoch(base_model, base_opt, base_batches)
    warmup_snap = snapshot_training_state(base_model, base_opt)

    rows: list[dict[str, Any]] = []
    for lam_spec in t_cfg["lambdas"]:
        lam_label = str(lam_spec)
        set_full_determinism(seed)
        model_a = create_f64_mlp(
            input_dim=processed.X_train_scaled.shape[1],
            num_classes=num_classes,
            hidden_dims=t_cfg["hidden_dims"],
            activation=str(t_cfg["activation"]),
            seed=seed,
        )
        opt_a = optim.Adam(model_a.parameters(), lr=lr, weight_decay=wd)
        restore_training_state(model_a, opt_a, warmup_snap)

        set_full_determinism(seed)
        model_b = create_f64_mlp(
            input_dim=processed.X_train_scaled.shape[1],
            num_classes=num_classes,
            hidden_dims=t_cfg["hidden_dims"],
            activation=str(t_cfg["activation"]),
            seed=seed,
        )
        opt_b = optim.Adam(model_b.parameters(), lr=lr, weight_decay=wd)
        restore_training_state(model_b, opt_b, warmup_snap)

        history: list[dict[str, Any]] = []
        max_diff_b = 0.0
        acc_ratios: list[float] = []
        sp_e_list: list[float] = []
        kt_e_list: list[float] = []
        inv_e_list: list[float] = []
        sh_e_list: list[float] = []
        sp_all_list: list[float] = []
        inv_all_list: list[float] = []

        ep0_metrics: dict[str, Any] = {}

        for ep in range(eval_epochs):
            lam_val = _lambda_for_epoch(lam_spec, ep, common)
            losses = evaluate_batch_losses_f64(model_a, base_batches)

            all_items = sorted(
                [(lb, b.batch_id, b.ddcl_rank) for b, lb in zip(base_batches, losses)],
                key=lambda x: (x[0], x[1]),
            )
            easy_items = sorted(
                [(lb, b.batch_id, b.ddcl_rank) for b, lb in zip(base_batches, losses) if lb < lam_val],
                key=lambda x: (x[0], x[1]),
            )

            div_all = compute_batch_order_divergence([x[2] for x in all_items])
            div_e = compute_batch_order_divergence([x[2] for x in easy_items])

            res_a = run_alg2_epoch(
                model_a, opt_a, base_batches, lambda_val=lam_val, epoch=ep,
                sort_batches=True, empty_easy_policy=empty_policy,
            )
            run_alg2_epoch(
                model_b, opt_b, rev_batches, lambda_val=lam_val, epoch=ep,
                sort_batches=True, empty_easy_policy=empty_policy,
            )
            diff_b = max_weight_diff(model_a.state_dict(), model_b.state_dict())
            if diff_b > max_diff_b:
                max_diff_b = diff_b

            n_total_b = len(base_batches)
            acc_ratio = res_a.n_easy / max(1, n_total_b)
            acc_ratios.append(acc_ratio)
            if not math.isnan(div_e["spearman_rho"]):
                sp_e_list.append(div_e["spearman_rho"])
                kt_e_list.append(div_e["kendall_tau"])
                inv_e_list.append(div_e["inversion_rate"])
                sh_e_list.append(div_e["mean_abs_rank_shift"])
            if not math.isnan(div_all["spearman_rho"]):
                sp_all_list.append(div_all["spearman_rho"])
                inv_all_list.append(div_all["inversion_rate"])

            if ep == 0:
                ep0_metrics = {
                    "ep0_accepted_ratio": float(acc_ratio),
                    "ep0_n_easy": int(res_a.n_easy),
                    "ep0_n_total": int(n_total_b),
                    "ep0_spearman_E": _clean_float(div_e["spearman_rho"]),
                    "ep0_kendall_E": _clean_float(div_e["kendall_tau"]),
                    "ep0_inversion_rate_E": _clean_float(div_e["inversion_rate"]),
                    "ep0_rank_shift_E": _clean_float(div_e["mean_abs_rank_shift"]),
                    "ep0_spearman_all": _clean_float(div_all["spearman_rho"]),
                    "ep0_inversion_rate_all": _clean_float(div_all["inversion_rate"]),
                }

            h_row: dict[str, Any] = {
                "epoch": warmup_epochs + ep,
                "eval_epoch": ep,
                "lambda": lam_val,
                "accepted_ratio": acc_ratio,
                "n_easy": res_a.n_easy,
                "weight_diff_B_vs_A": diff_b,
            }
            if not math.isnan(div_e["spearman_rho"]):
                h_row["spearman_E"] = div_e["spearman_rho"]
                h_row["kendall_E"] = div_e["kendall_tau"]
                h_row["inversion_rate_E"] = div_e["inversion_rate"]
                h_row["rank_shift_E"] = div_e["mean_abs_rank_shift"]
            if not math.isnan(div_all["spearman_rho"]):
                h_row["spearman_all"] = div_all["spearman_rho"]
                h_row["inversion_rate_all"] = div_all["inversion_rate"]
            history.append(h_row)

        summary_row = {
            **ep0_metrics,
            "mean_accepted_ratio": float(np.mean(acc_ratios)),
            "mean_spearman_E": _clean_float(float(np.mean(sp_e_list)) if sp_e_list else float("nan")),
            "mean_kendall_E": _clean_float(float(np.mean(kt_e_list)) if kt_e_list else float("nan")),
            "mean_inversion_rate_E": _clean_float(float(np.mean(inv_e_list)) if inv_e_list else float("nan")),
            "mean_rank_shift_E": _clean_float(float(np.mean(sh_e_list)) if sh_e_list else float("nan")),
            "mean_spearman_all": _clean_float(float(np.mean(sp_all_list)) if sp_all_list else float("nan")),
            "mean_inversion_rate_all": _clean_float(float(np.mean(inv_all_list)) if inv_all_list else float("nan")),
            "max_weight_diff_B_vs_A": float(max_diff_b),
            "valid_epochs_E": int(len(sp_e_list)),
        }

        run_id = f"TN1b-{ds}-{strategy}-lam{lam_label}-s{seed}"
        _save_run_record(records_dir, run_id, {
            "run_id": run_id,
            "tags": list(cfg["tracking"]["tags"]),
            "config": {
                "experiment": "TN1b",
                "dataset_id": ds,
                "strategy": strategy,
                "lambda_spec": lam_label,
                "seed": seed,
                "warmup_epochs": warmup_epochs,
                "eval_epochs": eval_epochs,
                "batch_size": batch_size,
                "dtype": common["dtype"],
            },
            "summary": summary_row,
            "history": history,
        })
        rows.append({"dataset": ds, "strategy": strategy, "seed": seed, "lambda_spec": lam_label, **summary_row, "run_id": run_id})

    return rows


def build_summary_tables(out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Aggregate CSV outputs into structured R1, R2, R3 summary tables and verdicts."""
    tol = float(cfg["decision_criteria"]["weight_match_tol"])
    eq_pp = float(cfg["decision_criteria"]["accuracy_equivalence_pp"])
    shift_pp = float(cfg["decision_criteria"]["acceptance_shift_pp"])
    summary: dict[str, Any] = {}

    tn1_path = out_dir / "tn1_results.csv"
    if tn1_path.is_file():
        df1 = pd.read_csv(tn1_path)
        r1_rows = []
        for (ds, lam), g in df1.groupby(["dataset", "lambda_spec"], sort=False):
            def max_col(cond: str, col: str) -> float:
                sub = g[g["condition"] == cond][col]
                return float(sub.max()) if len(sub) else float("nan")

            d_ap = max_col("A_prime", "max_weight_diff_vs_A")
            d_b = max_col("B", "max_weight_diff_vs_A")
            d_c = max_col("C", "max_weight_diff_vs_A")
            d_d = max_col("D", "max_weight_diff_vs_A")
            d_e2 = max_col("E2", "max_weight_diff_vs_E1")
            a_sub = g[g["condition"] == "A"]
            mean_acc = float(a_sub["mean_accepted_ratio"].mean())
            min_steps = int(a_sub["total_optimizer_steps"].min())
            valid = bool((d_ap <= tol) and (min_steps > 0) and ((d_d > tol) or (d_e2 > tol)))
            invariance_ok = bool(valid and (d_b <= tol) and (d_c <= tol))
            r1_rows.append({
                "dataset": ds,
                "lambda_spec": str(lam),
                "mean_accepted_ratio": round(mean_acc, 4),
                "delta_A_prime_A": d_ap,
                "delta_B_A": d_b,
                "delta_C_A": d_c,
                "delta_D_A": d_d,
                "delta_E2_E1": d_e2,
                "valid": valid,
                "invariance_confirmed": invariance_ok,
            })
        summary["R1"] = r1_rows

    tn1b_path = out_dir / "tn1b_results.csv"
    if tn1b_path.is_file():
        df1b = pd.read_csv(tn1b_path)
        r1b_rows = []
        for (ds, strat, lam), g in df1b.groupby(["dataset", "strategy", "lambda_spec"], sort=False):
            ep0_sp = g["ep0_spearman_E"].dropna()
            ep0_inv = g["ep0_inversion_rate_E"].dropna()
            m_sp = g["mean_spearman_E"].dropna()
            m_kt = g["mean_kendall_E"].dropna()
            m_inv = g["mean_inversion_rate_E"].dropna()
            m_sh = g["mean_rank_shift_E"].dropna()
            m_sp_all = g["mean_spearman_all"].dropna()
            r1b_rows.append({
                "dataset": str(ds),
                "strategy": str(strat),
                "lambda_spec": str(lam),
                "valid_seeds_ep0": int(len(ep0_sp)),
                "valid_seeds_mean": int(len(m_sp)),
                "ep0_accept_pct": round(100.0 * float(g["ep0_accepted_ratio"].mean()), 2),
                "ep0_spearman_E": round(float(ep0_sp.mean()), 4) if len(ep0_sp) else None,
                "ep0_inversion_E_pct": round(100.0 * float(ep0_inv.mean()), 2) if len(ep0_inv) else None,
                "mean_accept_pct": round(100.0 * float(g["mean_accepted_ratio"].mean()), 2),
                "mean_spearman_E": round(float(m_sp.mean()), 4) if len(m_sp) else None,
                "mean_kendall_E": round(float(m_kt.mean()), 4) if len(m_kt) else None,
                "mean_inversion_E_pct": round(100.0 * float(m_inv.mean()), 2) if len(m_inv) else None,
                "mean_rank_shift_E": round(float(m_sh.mean()), 4) if len(m_sh) else None,
                "mean_spearman_all": round(float(m_sp_all.mean()), 4) if len(m_sp_all) else None,
                "max_delta_B_A": float(g["max_weight_diff_B_vs_A"].max()),
            })
        summary["R1b"] = r1b_rows

    tn2_path = out_dir / "tn2_results.csv"
    if tn2_path.is_file():
        df2 = pd.read_csv(tn2_path)
        r2_rows = []
        for ds, g_ds in df2.groupby("dataset", sort=False):
            a_by_seed = g_ds[g_ds["condition"] == "A"].set_index("seed")["test_accuracy"] * 100.0
            for cond in ["A", "D", "E1", "E2"]:
                sub = g_ds[g_ds["condition"] == cond].set_index("seed")
                if sub.empty:
                    continue
                acc_pct = sub["test_accuracy"] * 100.0
                f1_pct = sub["test_macro_f1"] * 100.0
                r0_pct = sub["test_recall_class_0"] * 100.0
                r1_pct = sub["test_recall_class_1"] * 100.0
                steps_mean = float(sub["total_optimizer_steps"].mean())
                row: dict[str, Any] = {
                    "dataset": ds,
                    "condition": cond,
                    "n_seeds": int(len(sub)),
                    "acc_mean": round(float(acc_pct.mean()), 3),
                    "acc_sd": round(float(acc_pct.std(ddof=1)), 3),
                    "macro_f1_mean": round(float(f1_pct.mean()), 3),
                    "recall_0_mean": round(float(r0_pct.mean()), 3),
                    "recall_1_mean": round(float(r1_pct.mean()), 3),
                    "steps_mean": round(steps_mean, 1),
                }
                if cond != "A":
                    common_seeds = sorted(set(acc_pct.index) & set(a_by_seed.index))
                    diffs = [float(acc_pct.loc[s] - a_by_seed.loc[s]) for s in common_seeds]
                    m95, lo95, hi95 = paired_ci(diffs, alpha=0.05)
                    _, lo90, hi90 = paired_ci(diffs, alpha=0.10)
                    if lo95 > 0:
                        verdict = "P2"
                    elif hi95 < 0:
                        verdict = "P1"
                    elif lo90 >= -eq_pp and hi90 <= eq_pp:
                        verdict = "P3"
                    else:
                        verdict = "P4"
                    row.update({
                        "delta_vs_A_mean_pp": round(m95, 3),
                        "ci95_low_pp": round(lo95, 3),
                        "ci95_high_pp": round(hi95, 3),
                        "ci90_low_pp": round(lo90, 3),
                        "ci90_high_pp": round(hi90, 3),
                        "verdict": verdict,
                    })
                r2_rows.append(row)
        summary["R2"] = r2_rows

    tn3_path = out_dir / "tn3_results.csv"
    if tn3_path.is_file():
        df3 = pd.read_csv(tn3_path)
        r3_tn3 = []
        for rho, g in df3.groupby("rho"):
            r3_tn3.append({
                "rho": float(rho),
                "entropy_floor": round(float(g["entropy_floor"].iloc[0]), 4),
                "bayes_accept_04_pct": round(100.0 * float(g["bayes_accept_04"].iloc[0]), 2),
                "bayes_accept_06_pct": round(100.0 * float(g["bayes_accept_06"].iloc[0]), 2),
                "train_accept_04_pct": round(100.0 * float(g["train_accept_04"].mean()), 2),
                "eval_accept_04_pct": round(100.0 * float(g["eval_accept_04"].mean()), 2),
                "train_accept_06_pct": round(100.0 * float(g["train_accept_06"].mean()), 2),
                "eval_accept_06_pct": round(100.0 * float(g["eval_accept_06"].mean()), 2),
                "eval_accuracy_pct": round(100.0 * float(g["eval_accuracy"].mean()), 2),
                "eval_mean_loss": round(float(g["eval_mean_loss"].mean()), 4),
            })
        summary["R3_TN3"] = r3_tn3
        ev06_span = max(r["eval_accept_06_pct"] for r in r3_tn3) - min(r["eval_accept_06_pct"] for r in r3_tn3)
        ev04_span = max(r["eval_accept_04_pct"] for r in r3_tn3) - min(r["eval_accept_04_pct"] for r in r3_tn3)
        summary["TN3_strong_shift_06"] = bool(ev06_span >= shift_pp)
        summary["TN3_strong_shift_04"] = bool(ev04_span >= shift_pp)

    tn4a_path = out_dir / "tn4a_results.csv"
    if tn4a_path.is_file():
        df4a = pd.read_csv(tn4a_path)
        r3_tn4a = []
        for k_val, g in df4a.groupby("k_classes"):
            fe04 = g["first_accept_epoch_eval_04"]
            fe06 = g["first_accept_epoch_eval_06"]
            r3_tn4a.append({
                "k_classes": int(k_val),
                "ln_K": round(float(g["ln_K"].iloc[0]), 3),
                "init_mean_batch_loss": round(float(g["init_mean_batch_loss"].mean()), 3),
                "ep1_eval_accept_04_pct": round(100.0 * float(g["ep1_eval_accept_04"].mean()), 2),
                "ep1_eval_accept_06_pct": round(100.0 * float(g["ep1_eval_accept_06"].mean()), 2),
                "train_accept_04_pct": round(100.0 * float(g["train_accept_04"].mean()), 2),
                "eval_accept_04_pct": round(100.0 * float(g["eval_accept_04"].mean()), 2),
                "train_accept_06_pct": round(100.0 * float(g["train_accept_06"].mean()), 2),
                "eval_accept_06_pct": round(100.0 * float(g["eval_accept_06"].mean()), 2),
                "first_accept_epoch_eval_04_mean": round(float(fe04[fe04 > 0].mean()), 2) if (fe04 > 0).any() else -1.0,
                "first_accept_epoch_eval_06_mean": round(float(fe06[fe06 > 0].mean()), 2) if (fe06 > 0).any() else -1.0,
                "eval_accuracy_pct": round(100.0 * float(g["eval_accuracy"].mean()), 2),
                "eval_mean_loss": round(float(g["eval_mean_loss"].mean()), 4),
            })
        summary["R3_TN4a"] = r3_tn4a

    tn4b_path = out_dir / "tn4b_results.csv"
    if tn4b_path.is_file():
        df4b = pd.read_csv(tn4b_path)
        r3_tn4b = []
        for (k_val, pol), g in df4b.groupby(["k_classes", "policy"], sort=False):
            r3_tn4b.append({
                "k_classes": int(k_val),
                "policy": str(pol),
                "ln_K": round(float(g["ln_K"].iloc[0]), 3),
                "init_mean_batch_loss": round(float(g["init_mean_batch_loss"].mean()), 3),
                "ep0_n_easy_mean": round(float(g["ep0_n_easy"].mean()), 2),
                "ep0_steps_mean": round(float(g["ep0_optimizer_steps"].mean()), 1),
                "total_steps_mean": round(float(g["total_optimizer_steps"].mean()), 1),
                "eval_accuracy_pct": round(100.0 * float(g["eval_accuracy"].mean()), 2),
            })
        summary["R3_TN4b"] = r3_tn4b

    (out_dir / "summary_tables.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run W1 Self-Paced Learning Critique experiments (TN1-TN4).")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "w1_spl_critique.yaml")
    ap.add_argument("--experiments", nargs="+", default=["tn1", "tn1b", "tn2", "tn3", "tn4"],
                    choices=["tn1", "tn1b", "tn2", "tn3", "tn4"])
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["output_dir"]

    counts = {
        "tn1": len(cfg["tn1"]["datasets"]) * len(cfg["tn1"]["lambdas"]) * len(cfg["tn1"]["conditions"]) * len(cfg["tn1"]["seeds"]),
        "tn1b": len(cfg["tn1b"]["datasets"]) * len(cfg["tn1b"]["strategies"]) * len(cfg["tn1b"]["lambdas"]) * len(cfg["tn1b"]["seeds"]),
        "tn2": len(cfg["tn2"]["datasets"]) * len(cfg["tn2"]["conditions"]) * len(cfg["tn2"]["seeds"]),
        "tn3": len(cfg["tn3"]["rhos"]) * len(cfg["tn3"]["seeds"]),
        "tn4": len(cfg["tn4"]["k_values"]) * (1 + len(cfg["tn4"]["tn4b_policies"])) * len(cfg["tn4"]["seeds"]),
    }
    print(f"[*] Config: {args.config} | Output: {out_dir} | Workers: {args.workers}", flush=True)
    for exp in args.experiments:
        print(f"    - {exp.upper()}: {counts[exp]} runs", flush=True)
    print(f"    Total planned runs: {sum(counts[e] for e in args.experiments)}", flush=True)
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    syn_manifest: dict[str, Any] = {}
    manifest_path = out_dir / "synthetic_manifest.json"
    if manifest_path.is_file():
        syn_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    t0 = time.time()
    workers = max(1, int(args.workers))

    if "tn1" in args.experiments:
        ts = time.time()
        print("[*] Running TN1...", flush=True)
        jobs = [(ds, seed, cfg, str(out_dir)) for ds in cfg["tn1"]["datasets"] for seed in cfg["tn1"]["seeds"]]
        all_rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res_rows in ex.map(_worker_tn1_seed, jobs):
                all_rows.extend(res_rows)
        df1 = pd.DataFrame(all_rows)
        df1.to_csv(out_dir / "tn1_results.csv", index=False)
        print(f"[+] TN1 complete: {len(df1)} runs in {time.time() - ts:.1f}s", flush=True)

    if "tn1b" in args.experiments:
        ts = time.time()
        print("[*] Running TN1b (10-epoch warm-up DDCL vs SPL rank divergence)...", flush=True)
        jobs_1b = [
            (ds, strat, seed, cfg, str(out_dir))
            for ds in cfg["tn1b"]["datasets"]
            for strat in cfg["tn1b"]["strategies"]
            for seed in cfg["tn1b"]["seeds"]
        ]
        all_rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            done = 0
            futs = [ex.submit(_worker_tn1b_seed, j) for j in jobs_1b]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if done % 20 == 0 or done == len(jobs_1b):
                    print(f"    TN1b progress: {done}/{len(jobs_1b)} dataset-strategy-seeds ({time.time() - ts:.1f}s)", flush=True)
        df1b = pd.DataFrame(all_rows).sort_values(["dataset", "strategy", "lambda_spec", "seed"]).reset_index(drop=True)
        df1b.to_csv(out_dir / "tn1b_results.csv", index=False)
        print(f"[+] TN1b complete: {len(df1b)} runs in {time.time() - ts:.1f}s", flush=True)

    if "tn2" in args.experiments:
        ts = time.time()
        print("[*] Running TN2...", flush=True)
        jobs = [(ds, seed, cfg, str(out_dir)) for ds in cfg["tn2"]["datasets"] for seed in cfg["tn2"]["seeds"]]
        all_rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            done = 0
            futs = [ex.submit(_worker_tn2_seed, j) for j in jobs]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if done % 15 == 0 or done == len(jobs):
                    print(f"    TN2 progress: {done}/{len(jobs)} dataset-seeds ({time.time() - ts:.1f}s)", flush=True)
        df2 = pd.DataFrame(all_rows).sort_values(["dataset", "seed", "condition"]).reset_index(drop=True)
        df2.to_csv(out_dir / "tn2_results.csv", index=False)
        print(f"[+] TN2 complete: {len(df2)} runs in {time.time() - ts:.1f}s", flush=True)

    if "tn3" in args.experiments:
        ts = time.time()
        print("[*] Running TN3...", flush=True)
        jobs = [(float(rho), cfg, str(out_dir)) for rho in cfg["tn3"]["rhos"]]
        all_rows = []
        m3: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r_rows, meta in ex.map(_worker_tn3_rho, jobs):
                all_rows.extend(r_rows)
                m3[f"rho_{meta['rho']:.2f}"] = meta
        df3 = pd.DataFrame(all_rows).sort_values(["rho", "seed"]).reset_index(drop=True)
        df3.to_csv(out_dir / "tn3_results.csv", index=False)
        syn_manifest["tn3"] = m3
        print(f"[+] TN3 complete: {len(df3)} runs in {time.time() - ts:.1f}s", flush=True)

    if "tn4" in args.experiments:
        ts = time.time()
        print("[*] Running TN4a + TN4b...", flush=True)
        jobs = [(int(k), cfg, str(out_dir)) for k in cfg["tn4"]["k_values"]]
        rows_a: list[dict[str, Any]] = []
        rows_b: list[dict[str, Any]] = []
        m4: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for ra, rb, meta in ex.map(_worker_tn4_k, jobs):
                rows_a.extend(ra)
                rows_b.extend(rb)
                m4[f"K_{meta['k_classes']}"] = meta
        df4a = pd.DataFrame(rows_a).sort_values(["k_classes", "seed"]).reset_index(drop=True)
        df4b = pd.DataFrame(rows_b).sort_values(["k_classes", "policy", "seed"]).reset_index(drop=True)
        df4a.to_csv(out_dir / "tn4a_results.csv", index=False)
        df4b.to_csv(out_dir / "tn4b_results.csv", index=False)
        syn_manifest["tn4"] = m4
        print(f"[+] TN4 complete: {len(df4a)} TN4a + {len(df4b)} TN4b runs in {time.time() - ts:.1f}s", flush=True)

    if syn_manifest:
        manifest_path.write_text(json.dumps(syn_manifest, indent=2) + "\n", encoding="utf-8")

    summary = build_summary_tables(out_dir, cfg)
    print(f"[+] All requested experiments finished in {time.time() - t0:.1f}s", flush=True)
    for key in ("R1", "R1b", "R2", "R3_TN3", "R3_TN4a", "R3_TN4b"):
        if key in summary:
            print(f"\n=== {key} ===", flush=True)
            print(pd.DataFrame(summary[key]).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
