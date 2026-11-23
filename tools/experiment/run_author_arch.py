"""R1 rerun with the AUTHORS' per-dataset network architecture (only the architecture changes).

Purpose
-------
The official R1 benchmark (configs/single_model.yaml, outputs/single_model) uses one fixed MLP (64, 32).
The authors tuned a different network for every dataset. This script re-runs the SAME protocol
(same splits, shuffled train order, 200 epochs, 30 seeds, 6 strategies, Adam lr 1e-3, batch 32, SPL
settings) and changes ONLY the model: hidden layers, activations and the dropout layer taken from the
hyper-parameter table of the authors' public repository (values only, no code is copied).
Initialisation, optimiser, loss, batches, curriculum and SPL stay the group's own.

It uses the official runner (`dddcl.runner.execute_single_run`), so a run with the default model would
reproduce the official run exactly (checked on haberman / no_curriculum / seed 0).

Results go to ``outputs/runs_author_arch/`` (never to an official directory).

W&B (offline, for upload later with tools/wandb/sync_wandb.py)
--------------------------------------------------------
* Same project as the main runs (``tracking.project`` of single_model.yaml).
* The W&B run id is the run id, and W&B resumes a run that has the same id. To keep these runs from
  overwriting the official ones, every run id here ends with ``_author_arch``
  (e.g. ``haberman_no_curriculum_s0_author_arch``); the run directory has the same name.
* Static tags are ``reproduction, arch_ablation, author_arch`` (the official runs use
  ``reproduction, final, headline``); dataset and strategy tags are added per run.
* The W&B config also records ``architecture``, ``hidden_dims``, ``activations`` and ``dropout_before_output``.

Usage (run from the ML_Project_DDDCL folder)
--------------------------------------------
  python tools/experiment/run_author_arch.py --dataset haberman
  python tools/experiment/run_author_arch.py --dataset all          # the 8 light datasets, one after another
Runs that already have a completed ``status.json`` are skipped, so the command can be repeated to resume.
ISOLET and Optical Digits are deliberately not included (heavy); see outputs/gap_analysis/group_ablation_runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # the runner resolves outputs/splits, hf_release and configs/ relative to the project root
os.environ.setdefault("WANDB_SILENT", "true")
os.environ.setdefault("WANDB__SERVICE_WAIT", "300")

import torch.nn as nn  # noqa: E402

import dddcl.runner as R  # noqa: E402
import dddcl.training.loop as loop_module  # noqa: E402
from dddcl.models.mlp import MLPClassifier  # noqa: E402
from dddcl.tracking import ExperimentTracker  # noqa: E402

RUN_SUFFIX = "_author_arch"
STATIC_TAGS = ["reproduction", "arch_ablation", "author_arch"]
CONFIG_PATH = ROOT / "configs" / "single_model.yaml"
DEFAULT_OUT_DIR = ROOT / "outputs" / "runs_author_arch"

# Values from the hyper-parameter table in DDCL/curriculum_lib.py (authors' repository, commit c72c344).
# The single dropout layer sits just before the output layer, as in that code (dataset_create_model).
AUTHOR_ARCH: dict[str, dict] = {
    "haberman": {"layers": [(352, "relu"), (512, "tanh"), (16, "relu"), (16, "relu"), (16, "relu")], "dropout": 0.1},
    "banknote": {"layers": [(480, "tanh")], "dropout": 0.4},
    "breast_cancer_diagnostic": {"layers": [(400, "tanh")], "dropout": 0.4},
    "cancer": {"layers": [(16, "relu"), (336, "relu"), (16, "relu"), (16, "relu"), (16, "relu")], "dropout": 0.0},
    "liver": {"layers": [(112, "relu"), (224, "tanh"), (208, "relu"), (16, "relu"), (16, "relu")], "dropout": 0.2},
    "pima": {"layers": [(16, "relu")] * 5, "dropout": 0.4},
    "new_thyroid": {"layers": [(16, "relu")] * 5, "dropout": 0.5},
    "clean1": {"layers": [(384, "relu"), (160, "tanh"), (240, "tanh"), (16, "relu"), (16, "relu")], "dropout": 0.1},
}
AUTHOR_ARCH["isolet"] = {"layers": [(512, "relu")], "dropout": 0.0}
AUTHOR_ARCH["optical_digits"] = {"layers": [(512, "tanh"), (192, "relu"), (160, "tanh"), (480, "relu"), (80, "tanh")], "dropout": 0.3}
HEAVY_DATASETS = ["isolet", "optical_digits"]  # only run when named explicitly; '--dataset all' skips them
LIGHT_DATASETS = [d for d in AUTHOR_ARCH if d not in HEAVY_DATASETS]
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}


class LayerwiseMLP(MLPClassifier):
    """MLPClassifier with per-layer activations and one dropout layer before the output.

    Reuses the project's forward / loss / predict / initialisation code; only ``self.network`` differs.
    """

    def __init__(self, input_dim: int, num_classes: int, layers: list[tuple[int, str]],
                 dropout: float, seed: int | None = None) -> None:
        super().__init__(input_dim=input_dim, num_classes=num_classes,
                         hidden_dims=[u for u, _ in layers], dropout_rate=0.0, seed=None)
        stack: list[nn.Module] = []
        prev = input_dim
        for units, act in layers:
            stack += [nn.Linear(prev, units), ACTIVATIONS[act]()]
            prev = units
        if dropout > 0.0:
            stack.append(nn.Dropout(p=dropout))
        stack.append(nn.Linear(prev, self.output_dim))
        self.network = nn.Sequential(*stack)
        self.dropout_rate = dropout
        self.reset_parameters(seed=seed)  # same deterministic initialisation scheme as the project


def install_model_factory(dataset: str) -> dict:
    """Make the official runner build the authors' network for ``dataset`` (this process only)."""
    spec = AUTHOR_ARCH[dataset]

    def factory(input_dim, num_classes, hidden_dims=None, dropout_rate=0.0, activation="relu", seed=None):
        return LayerwiseMLP(input_dim, num_classes, spec["layers"], spec["dropout"], seed=seed)

    R.create_mlp_model = factory
    return spec


def install_run_id_suffix() -> None:
    """Append RUN_SUFFIX to every run id so W&B ids and run directories never collide with official runs."""
    original = R.compute_run_id

    def compute_run_id(dataset_id, strategy, seed):
        return original(dataset_id, strategy, seed) + RUN_SUFFIX

    R.compute_run_id = compute_run_id


def install_tracker_with_architecture(dataset: str, spec: dict) -> None:
    """Add the architecture to the W&B config of every run (the local resolved_config.json is unchanged)."""
    extra = {
        "architecture": "author_tuned",
        "hidden_dims": [u for u, _ in spec["layers"]],
        "activations": [a for _, a in spec["layers"]],
        "dropout_before_output": spec["dropout"],
    }

    class ArchTracker(ExperimentTracker):
        def __init__(self, run_dir, config, **kwargs):
            super().__init__(run_dir, {**dict(config), **extra}, **kwargs)

    R.ExperimentTracker = ArchTracker


def install_checkpoint_retry(max_attempts: int = 8, base_delay: float = 0.2) -> None:
    """Retry checkpoint saving when Windows briefly locks the file (antivirus, indexer)."""
    original = loop_module.save_checkpoint
    if getattr(original, "_has_retry", False):
        return

    def save_with_retry(*args, **kwargs):
        for attempt in range(1, max_attempts + 1):
            try:
                return original(*args, **kwargs)
            except PermissionError:
                if attempt == max_attempts:
                    raise
                time.sleep(base_delay * attempt)

    save_with_retry._has_retry = True  # type: ignore[attr-defined]
    loop_module.save_checkpoint = save_with_retry


def run_dataset(cfg: dict, dataset: str, out_dir: Path, strategies: list[str], seeds: list[int]) -> None:
    spec = install_model_factory(dataset)
    install_tracker_with_architecture(dataset, spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"architecture_{dataset}.json").write_text(json.dumps({
        "dataset": dataset, "source": "DDCL/curriculum_lib.py hyperparameter_values (authors' repository, commit c72c344)",
        "layers": [list(x) for x in spec["layers"]], "dropout_before_output": spec["dropout"],
        "config": "configs/single_model.yaml (only the model differs)",
    }, indent=2), encoding="utf-8")

    total = len(strategies) * len(seeds)
    done = skipped = 0
    failed: list[str] = []
    t0 = time.time()
    for strategy in strategies:
        for seed in seeds:
            run_id = R.compute_run_id(dataset, strategy, seed)
            status = out_dir / run_id / "status.json"
            if status.is_file():
                skipped += 1
                continue
            t1 = time.time()
            try:
                res = R.execute_single_run(raw_config=cfg, dataset_id=dataset, strategy=strategy, seed=seed,
                                           runs_dir=out_dir, splits_dir=ROOT / "outputs" / "splits",
                                           release_dir=ROOT / "hf_release", resume=True)
            except Exception as exc:  # keep going; rerun the command to retry
                failed.append(run_id)
                print(f"{run_id:<52} FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            print(f"{run_id:<52} acc {res.get('test_accuracy', 0) * 100:6.2f}  {time.time() - t1:5.1f}s", flush=True)
    print(f"[{dataset}] {done} run, {skipped} skipped, {len(failed)} failed of {total}; {time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"[{dataset}] failed: {failed}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                        help=f"one of {LIGHT_DATASETS + HEAVY_DATASETS}, or 'all' (= the light ones only)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=int, default=30, help="number of seeds, 0..N-1 (default 30)")
    parser.add_argument("--strategies", nargs="*", default=None, help="default: the 6 strategies of the config")
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads per process")
    parser.add_argument("--wandb-mode", default=None, help="override tracking.mode (default: offline from the config)")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)

    datasets = LIGHT_DATASETS if args.dataset == "all" else [args.dataset]
    for d in datasets:
        if d not in AUTHOR_ARCH:
            sys.exit(f"Dataset '{d}' has no author architecture here. Light datasets: {LIGHT_DATASETS}")

    cfg = R.load_yaml_or_json_config(CONFIG_PATH)
    cfg.pop("architecture", None)  # this script installs its own model factory (AUTHOR_ARCH below)
    cfg["runs_dir"] = str(args.out_dir)
    tracking = dict(cfg.get("tracking", {}))
    tracking["tags"] = list(STATIC_TAGS)
    if args.wandb_mode:
        tracking["mode"] = args.wandb_mode
    cfg["tracking"] = tracking
    strategies = args.strategies or list(cfg["strategies"])
    seeds = list(range(args.seeds))

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    install_run_id_suffix()
    install_checkpoint_retry()
    print(f"out_dir={out_dir}  project={tracking.get('project')}  mode={tracking.get('mode')}  tags={STATIC_TAGS}", flush=True)
    for d in datasets:
        run_dataset(cfg, d, out_dir, strategies, seeds)


if __name__ == "__main__":
    main()
