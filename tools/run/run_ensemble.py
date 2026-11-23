"""CLI script to run the ensemble benchmark (Table 3 protocol) from one ensemble config.

Each run is one (dataset, ensemble, seed). The member networks are trained fresh with
`epochs` from the config (no reuse of the single-model runs), the ensemble is evaluated,
and everything is saved under `<runs_dir>/<dataset>_<ensemble>_s<seed>/`. Member runs go to
`<runs_dir>/members/` and have no W&B run; each ensemble has one W&B run (offline by default,
upload later with `wandb sync <run_dir>/wandb/offline-run-*`).

Usage:
  python tools/run/run_ensemble.py --dataset haberman
  python tools/run/run_ensemble.py --dataset new_thyroid
  python tools/run/run_ensemble.py --dataset all
  python tools/run/run_ensemble.py --config configs/ensemble.yaml --dataset all

Protocol flags in the config (all false = the group's own protocol; see dddcl/ensemble/config.py):
  author_dataset    the authors' ensemble files (needs `author_data_dir`) instead of the group's stratified split
  independent_init  each member network has its own weight-initialisation seed
  independent_split each member has its own train/validation split (same test set)

Voting and Standard Ensemble (defaults = the group's own):
  voting.tie_break              prior | smallest_label
  standard_ensemble.nn_strategy the network member of `standard_nn_svm`
  standard_ensemble.svm         C, kernel, gamma, scaler, train_rows, test_scaling
"""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import load_split, resolve_split_spec, split_cache_dir
from dddcl.ensemble import (
    ENSEMBLE_MEMBERS,
    ensemble_members,
    plan_ensemble_members,
    resolve_ensemble_flags,
    resolve_standard_settings,
    resolve_tie_break,
    validate_ensemble_config,
)
from dddcl.errors import ConfigError
from dddcl.ensemble import (
    EnsembleResult,
    evaluate_ddcl_6strategy_ensemble,
    evaluate_standard_paper_baseline,
    prepare_svm_inputs,
    save_ensemble_result,
)
from dddcl.models.architecture import load_architecture
from dddcl.runner import (
    compute_run_fingerprint,
    execute_single_run,
    get_dataset_bundle_smart,
    load_yaml_or_json_config,
    resolve_optimizer_config,
    resolve_run_suffix,
    run_id_tail,
)
from dddcl.tracking import DEFAULT_WANDB_PROJECT, ExperimentTracker, build_run_tags, format_run_name

def run_one_ensemble(
    cfg: dict,
    dataset_id: str,
    ensemble: str,
    seed: int,
    runs_dir: Path,
    splits_dir: Path,
    release_dir: Path,
    resume: bool,
) -> EnsembleResult:
    suffix, tail = resolve_run_suffix(cfg), run_id_tail(cfg)
    run_id = f"{dataset_id}_{ensemble}_s{seed}{tail}"
    run_path = runs_dir / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    members_dir = runs_dir / "members"
    members = ensemble_members(cfg, ensemble)
    tie_break, std = resolve_tie_break(cfg), resolve_standard_settings(cfg)
    t0 = time.time()

    # 1. Train the member networks. They have no W&B run of their own. A member that is already
    #    completed (e.g. no_curriculum, shared by both ensembles of the same seed) is not retrained.
    member_cfg = copy.deepcopy(cfg)
    member_cfg["tracking"] = {**(cfg.get("tracking") or {}), "mode": "disabled"}
    flags = resolve_ensemble_flags(cfg)
    split_spec = resolve_split_spec(cfg.get("split"))
    ds_bundle = get_dataset_bundle_smart(dataset_id, cfg, release_dir=release_dir)
    base_splits_dir, plans = plan_ensemble_members(cfg, ds_bundle, ensemble, seed, runs_dir, splits_dir)
    for plan in plans:
        member_status = members_dir / f"{dataset_id}_{plan.strategy}_s{seed}{tail}" / "status.json"
        if member_status.is_file():
            continue
        execute_single_run(
            raw_config=member_cfg,
            dataset_id=dataset_id,
            strategy=plan.strategy,
            seed=seed,
            runs_dir=members_dir,
            splits_dir=plan.splits_dir,
            release_dir=release_dir,
            resume=resume,
            init_seed=plan.init_seed,
            extra_fields=plan.extra_fields,
        )

    # 2. One W&B run per ensemble; only dataset, seed and ensemble strategy are recorded.
    tracking_cfg = cfg.get("tracking") or {}
    opt = resolve_optimizer_config(cfg.get("optimizer"))
    run_info = {
        "dataset": dataset_id, "strategy": ensemble, "seed": seed, "run_id": run_id,
        "suffix": suffix, "architecture": load_architecture(cfg["architecture"])["name"] if cfg.get("architecture") else "default",
        "optimizer": opt["name"], "learning_rate": opt["lr"], "epochs": int(cfg.get("epochs", 200)),
        "batch_size": int(cfg.get("batch_size", 32)), **{k: getattr(flags, k) for k in ("author_dataset", "independent_init", "independent_split")},
        "tie_break": tie_break, "nn_strategy": std.nn_strategy, "svm_c": std.C, "svm_kernel": std.kernel,
        "svm_gamma": std.gamma, "svm_scaler": std.scaler, "svm_train_rows": std.train_rows,
        "svm_test_scaling": std.test_scaling,
    }
    tracker = ExperimentTracker(
        run_dir=run_path,
        config={
            "run_id": run_id,
            "dataset_id": dataset_id,
            "ensemble": ensemble,
            "seed": seed,
        },
        wandb_mode=tracking_cfg.get("mode", "offline"),
        wandb_project=tracking_cfg.get("project") or DEFAULT_WANDB_PROJECT,
        tags=build_run_tags(tracking_cfg, dataset_id, ensemble, run_info),
        wandb_name=format_run_name(tracking_cfg.get("run_name"), run_info),
    )

    # 3. Combine the members' predictions (hard vote, D09 tie-break).
    try:
        if ensemble == "ddcl_6strategy":
            result = evaluate_ddcl_6strategy_ensemble(
                dataset_id=dataset_id,
                seed=seed,
                runs_dir=members_dir,
                splits_dir=split_cache_dir(base_splits_dir, split_spec),
                run_id_tail=tail,
                tie_break=tie_break,
            )
        else:
            # the SVM is trained on the split of the NN member it is paired with (`standard_ensemble.nn_strategy`)
            split_bundle = load_split(
                split_cache_dir(plans[0].splits_dir, split_spec) / dataset_id / f"seed_{seed}.json",
                bundle=ds_bundle,
            )
            proc = prepare_processed_split(ds_bundle, split_bundle)
            X_train, y_train, X_test = prepare_svm_inputs(proc, std.scaler, std.train_rows, std.test_scaling)
            result = evaluate_standard_paper_baseline(
                processed_X_train=X_train,
                y_train=y_train,
                processed_X_test=X_test,
                y_test=proc.y_test,
                test_ids=proc.test_ids,
                dataset_id=dataset_id,
                seed=seed,
                nn_prediction_file=members_dir / f"{dataset_id}_{std.nn_strategy}_s{seed}{tail}" / "predictions.csv",
                tie_break=tie_break,
                svm_params=std.svm_params(),
                prior_labels=proc.y_train,  # the class prior is the NN's train split, whatever rows the SVM saw
                nn_strategy=std.nn_strategy,
            )

        tracker.log_summary({
            "test_accuracy": result.metrics.get("accuracy"),
            "test_macro_f1": result.metrics.get("macro_f1"),
            "tie_count": result.tie_count,
            "tie_ratio": result.tie_ratio,
            "pairwise_disagreement_rate": result.diversity_stats.get("pairwise_disagreement_rate"),
            "num_members": result.num_members,
        })
    finally:
        tracker.finish()

    # 4. Save results; status.json is written last so a crashed run is retried.
    resolved_config = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "ensemble": ensemble,
        "seed": seed,
        "members": members,
        "epochs_per_member": int(cfg.get("epochs", 200)),
        "batch_size": int(cfg.get("batch_size", 32)),
        **flags.as_record(),  # only the flags that are on, so earlier runs keep their resolved_config
    }
    if tie_break != "prior":
        resolved_config["tie_break"] = tie_break
    if ensemble == "standard_nn_svm" and std.as_record():
        resolved_config["standard"] = std.as_record()
    with open(run_path / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(resolved_config, f, indent=2, sort_keys=True)
    save_ensemble_result(run_path / "metrics.json", result)

    duration = time.time() - t0
    with open(run_path / "status.json", "w", encoding="utf-8") as f:
        json.dump({
            "status": "completed",
            "run_id": run_id,
            "run_fingerprint": compute_run_fingerprint(resolved_config),
            "completed_at": time.time(),
            "duration_seconds": duration,
        }, f, indent=2)
    return result


def run_dataset_ensembles(
    config_path: Path,
    target_dataset: str,
    resume: bool = True,
) -> None:
    cfg = load_yaml_or_json_config(config_path)
    try:
        validate_ensemble_config(cfg)  # wrong names / flags / missing author files / stale members stop here
    except ConfigError as exc:
        sys.exit(f"[-] {exc}")
    runs_dir = Path(cfg.get("runs_dir", "outputs/ensemble"))
    splits_dir = Path("outputs/splits")
    release_dir = Path("hf_release")

    datasets = [target_dataset] if target_dataset != "all" else cfg.get("datasets", [])
    if target_dataset != "all" and target_dataset not in cfg.get("datasets", []):
        sys.exit(f"[-] Dataset '{target_dataset}' is not in the config's datasets: {cfg.get('datasets', [])}")
    ensembles = cfg.get("ensembles", [])
    unknown = [e for e in ensembles if e not in ENSEMBLE_MEMBERS]
    if unknown:
        sys.exit(f"[-] Unknown ensembles in config: {unknown}. Supported: {list(ENSEMBLE_MEMBERS)}")
    seeds = cfg.get("seeds", list(range(30)))

    total_runs = len(datasets) * len(ensembles) * len(seeds)
    print("=" * 65)
    print(f"Executing Ensemble Benchmark for {datasets}")
    print(f"Total ensembles: {total_runs} (Epochs/member: {cfg.get('epochs', 200)}, Seeds: {len(seeds)})")
    print(f"Target runs directory: {runs_dir}")
    print("=" * 65)

    completed_count = 0
    skipped_count = 0
    failed: list[str] = []
    t_start = time.time()

    run_index = 0
    for d in datasets:
        for e in ensembles:
            for seed in seeds:
                run_index += 1
                run_id = f"{d}_{e}_s{seed}{run_id_tail(cfg)}"
                if (runs_dir / run_id / "status.json").is_file():
                    skipped_count += 1
                    continue

                t0 = time.time()
                try:
                    res = run_one_ensemble(
                        cfg=cfg,
                        dataset_id=d,
                        ensemble=e,
                        seed=seed,
                        runs_dir=runs_dir,
                        splits_dir=splits_dir,
                        release_dir=release_dir,
                        resume=resume,
                    )
                except Exception as exc:  # keep the batch going; re-run to retry
                    failed.append(run_id)
                    print(f"[{run_index:3d}/{total_runs:3d}] {run_id:<36} -> FAILED: {type(exc).__name__}: {exc}")
                    continue
                dur = time.time() - t0
                completed_count += 1
                acc = res.metrics.get("accuracy", 0.0) * 100.0
                f1 = res.metrics.get("macro_f1", 0.0) * 100.0
                print(
                    f"[{run_index:3d}/{total_runs:3d}] {run_id:<36} -> "
                    f"Acc: {acc:5.2f}% | F1: {f1:5.2f}% | Ties: {res.tie_count:2d} | {dur:5.1f}s"
                )

    elapsed = time.time() - t_start
    print("\n" + "=" * 65)
    print(f"[+] DATASET '{target_dataset}' ENSEMBLES COMPLETE:")
    print(f"    - Newly completed: {completed_count}")
    print(f"    - Previously completed: {skipped_count}")
    print(f"    - Failed: {len(failed)}")
    print(f"    - Total duration: {elapsed:.1f}s ({elapsed/60:.1f} mins)")
    print("=" * 65)
    if failed:
        print("[!] Failed runs (re-run the same command to retry them):")
        for run_id in failed:
            print(f"    - {run_id}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run Ensemble Benchmark (Table 3 protocol)")
    parser.add_argument("--config", type=Path, default=Path("configs/ensemble.yaml"), help="Ensemble config file")
    parser.add_argument("--dataset", type=str, default="all", help="A dataset id listed in the config's `datasets`, or 'all'")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume partially trained members from their checkpoints (completed runs are still skipped)",
    )
    args = parser.parse_args()

    run_dataset_ensembles(
        config_path=args.config,
        target_dataset=args.dataset,
        resume=(not args.no_resume),
    )


if __name__ == "__main__":
    main()
