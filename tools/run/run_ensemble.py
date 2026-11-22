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
"""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import load_split
from dddcl.ensemble import (
    EnsembleResult,
    evaluate_ddcl_6strategy_ensemble,
    evaluate_standard_paper_baseline,
    save_ensemble_result,
)
from dddcl.runner import (
    compute_run_fingerprint,
    execute_single_run,
    get_dataset_bundle_smart,
    load_yaml_or_json_config,
)
from dddcl.tracking import DEFAULT_WANDB_PROJECT, ExperimentTracker, build_run_tags

# Member networks (one single-model run each) that make up every ensemble.
ENSEMBLE_MEMBERS = {
    "ddcl_6strategy": [
        "no_curriculum",
        "ddcl_density",
        "ddcl_point",
        "self_paced",
        "sp_ddcl_density",
        "sp_ddcl_point",
    ],
    "standard_nn_svm": ["no_curriculum"],
}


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
    protocol_id = cfg.get("protocol_id", "paper_interpretation_clean_v1")
    run_id = f"{dataset_id}_{ensemble}_s{seed}"
    run_path = runs_dir / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    members_dir = runs_dir / "members"
    members = ENSEMBLE_MEMBERS[ensemble]
    t0 = time.time()

    # 1. Train the member networks. They have no W&B run of their own. A member that is already
    #    completed (e.g. no_curriculum, shared by both ensembles of the same seed) is not retrained.
    member_cfg = copy.deepcopy(cfg)
    member_cfg["tracking"] = {**(cfg.get("tracking") or {}), "mode": "disabled"}
    for strategy in members:
        member_status = members_dir / f"{dataset_id}_{strategy}_s{seed}" / "status.json"
        if member_status.is_file():
            continue
        execute_single_run(
            raw_config=member_cfg,
            dataset_id=dataset_id,
            strategy=strategy,
            seed=seed,
            runs_dir=members_dir,
            splits_dir=splits_dir,
            release_dir=release_dir,
            resume=resume,
        )

    # 2. One W&B run per ensemble; only dataset, seed and ensemble strategy are recorded.
    tracking_cfg = cfg.get("tracking") or {}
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
        tags=build_run_tags(tracking_cfg, dataset_id, ensemble),
    )

    # 3. Combine the members' predictions (hard vote, D09 tie-break).
    try:
        if ensemble == "ddcl_6strategy":
            result = evaluate_ddcl_6strategy_ensemble(
                dataset_id=dataset_id,
                seed=seed,
                runs_dir=members_dir,
                splits_dir=splits_dir,
                protocol_id=protocol_id,
            )
        else:
            ds_bundle = get_dataset_bundle_smart(dataset_id, cfg, release_dir=release_dir)
            split_bundle = load_split(
                splits_dir / protocol_id / dataset_id / f"seed_{seed}.json",
                bundle=ds_bundle,
            )
            proc = prepare_processed_split(
                ds_bundle, split_bundle, train_order=str(cfg.get("train_order", "split"))
            )
            result = evaluate_standard_paper_baseline(
                processed_X_train=proc.X_train_scaled,
                y_train=proc.y_train,
                processed_X_test=proc.X_test_scaled,
                y_test=proc.y_test,
                test_ids=proc.test_ids,
                dataset_id=dataset_id,
                seed=seed,
                nn_prediction_file=members_dir / f"{dataset_id}_no_curriculum_s{seed}" / "predictions.csv",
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
        "protocol_id": protocol_id,
        "dataset_id": dataset_id,
        "ensemble": ensemble,
        "seed": seed,
        "members": members,
        "epochs_per_member": int(cfg.get("epochs", 200)),
        "batch_size": int(cfg.get("batch_size", 32)),
    }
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
                run_id = f"{d}_{e}_s{seed}"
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
