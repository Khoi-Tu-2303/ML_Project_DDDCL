"""Chạy 3 chiến lược (no_curriculum, ddcl_density, ddcl_point) trên release UCI nhỏ, song song theo tiến trình.

Run đã xong được bỏ qua. Cần chạy tools/experiment/uci_small_prepare.py trước.

Usage (chạy từ gốc repo):
  python tools/experiment/uci_small_run.py --workers 8
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from dddcl.runner import execute_single_run, load_yaml_or_json_config, validate_matrix_config

ROOT = Path("outputs/uci_small")
CONFIGS = ("configs/uci_small_base.yaml", "configs/uci_small_ddcl.yaml")


def run_one(config: str, dataset: str, strategy: str, seed: int) -> str:
    """Execute one run on a single thread; return its run id."""
    torch.set_num_threads(1)
    cfg = load_yaml_or_json_config(config)
    result = execute_single_run(
        cfg, dataset, strategy, seed,
        runs_dir=cfg["runs_dir"], splits_dir=ROOT / "splits", release_dir=ROOT / "release",
    )
    return result["run_id"]


def main() -> None:
    """Validate both configs, then run the whole matrix in a process pool."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = []
    for config in CONFIGS:
        cfg = load_yaml_or_json_config(config)
        validate_matrix_config(cfg, release_dir=ROOT / "release")
        jobs += [(config, d, s, n) for d in cfg["datasets"] for s in cfg["strategies"] for n in cfg["seeds"]]

    failed, start = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, *job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:  # keep going; run again to retry
                failed.append((futures[future], f"{type(exc).__name__}: {exc}"))
            if i % 40 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {len(failed)} failed, {time.time() - start:.0f}s", flush=True)
    for job, error in failed[:20]:
        print(job, error)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
