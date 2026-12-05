"""Experiment runner for DDDCL.

Handles config resolution, execution planning (--dry-run), idempotent run execution,
reproducible pipeline orchestration, and checkpoint resumption.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
import time
from typing import Any, Callable, Mapping
import warnings
import numpy as np
import torch
import torch.optim as optim
import yaml

from .curriculum.geometry import compute_geometry
from .curriculum.partition import partition_by_class
from .curriculum.resample import SMOTE_CLASSES, SMOTE_METHODS, SmoteSettings, resample_curriculum_bins
from .curriculum.scoring import ORDER_SOURCES, VALID_STRATEGIES, CurriculumResult, create_curriculum
from .data.author_files import load_author_bundle
from .data.hf import DatasetBundle, list_dataset_ids, load_dataset_from_hf, load_dataset_from_release
from .data.preprocess import ProcessedSplit, prepare_processed_split
from .data.splits import SplitBundle, get_or_create_split, resolve_split_spec
from .errors import ConfigError
from .metrics import compute_classification_metrics, save_metrics_json, save_predictions_csv
from .models.architecture import (
    DEFAULT_LAYERS,
    architecture_record,
    layers_for_dataset,
    load_architecture,
)
from .models.mlp import create_layerwise_mlp, create_mlp_model
from .tracking import (
    DEFAULT_WANDB_PROJECT,
    SINGLE_RUN_FIELDS,
    ExperimentTracker,
    build_run_tags,
    format_run_name,
    validate_tracking_config,
)
from .training.loop import create_curriculum_batches, evaluate_dataset, train_dddcl_model

_ORIGINAL_CREATE_MLP_MODEL = create_mlp_model  # detects tools that monkey-patch the model factory


def load_yaml_or_json_config(path: str | Path) -> dict[str, Any]:
    """Load config from YAML or JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        if p.suffix in (".yaml", ".yml"):
            return yaml.safe_load(f)
        return json.load(f)


# Optimizers selectable with `optimizer.name`. Hyper-parameters accepted per optimizer, with PyTorch defaults.
OPTIMIZERS: dict[str, type[optim.Optimizer]] = {"adam": optim.Adam}
OPTIMIZER_DEFAULTS: dict[str, dict[str, Any]] = {
    "adam": {"lr": 0.001, "weight_decay": 0.0, "betas": [0.9, 0.999], "eps": 1e-8},
}


def resolve_optimizer_config(opt_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return {name, **hyper-parameters} with defaults filled in; raise ConfigError on unknown name/keys."""
    opt_cfg = dict(opt_cfg or {})
    name = str(opt_cfg.pop("name", "adam")).lower()
    if name not in OPTIMIZERS:
        raise ConfigError(f"Unknown optimizer '{name}'.{_suggest(name, sorted(OPTIMIZERS))} Valid: {sorted(OPTIMIZERS)}")
    defaults = OPTIMIZER_DEFAULTS[name]
    unknown = sorted(set(opt_cfg) - set(defaults))
    if unknown:
        raise ConfigError(f"Unknown optimizer.{unknown} for '{name}'. Valid: {sorted(defaults)}")
    resolved = {**defaults, **opt_cfg}
    resolved["lr"] = float(resolved["lr"])
    resolved["weight_decay"] = float(resolved["weight_decay"])
    resolved["betas"] = [float(b) for b in resolved["betas"]]
    resolved["eps"] = float(resolved["eps"])
    return {"name": name, **resolved}


def build_optimizer(params, opt_cfg: Mapping[str, Any] | None) -> optim.Optimizer:
    """Create the optimizer selected by `optimizer.name` in the config."""
    resolved = resolve_optimizer_config(opt_cfg)
    kwargs = {k: v for k, v in resolved.items() if k != "name"}
    kwargs["betas"] = tuple(kwargs["betas"])
    return OPTIMIZERS[resolved["name"]](params, **kwargs)


def _suggest(name: object, choices: list[str]) -> str:
    close = difflib.get_close_matches(str(name), choices, n=1)
    return f" Did you mean '{close[0]}'?" if close else ""


def validate_matrix_config(
    raw_cfg: Mapping[str, Any],
    release_dir: str | Path = "hf_release",
) -> None:
    """Check `datasets`, `strategies`, `seeds` of an experiment config; raise ConfigError listing every problem.

    Dataset names are checked against the dataset manifest (local release, else the pinned HF manifest).
    If neither is available the dataset names cannot be checked and a warning is issued instead.
    """
    errors: list[str] = []

    for key in ("datasets", "strategies", "seeds"):
        values = raw_cfg.get(key)
        if not isinstance(values, list) or not values:
            errors.append(f"'{key}' must be a non-empty list.")
            continue
        dups = sorted({str(v) for v in values if values.count(v) > 1})
        if dups:
            errors.append(f"'{key}' has duplicated entries: {dups}.")

    try:
        resolve_optimizer_config(raw_cfg.get("optimizer"))
    except ConfigError as exc:
        errors.append(str(exc))

    arch_path = raw_cfg.get("architecture")
    if arch_path:
        try:
            arch = load_architecture(arch_path)
            for d in raw_cfg.get("datasets") or []:
                if isinstance(d, str):
                    layers_for_dataset(arch, d)
        except ConfigError as exc:
            errors.append(str(exc))

    seeds = raw_cfg.get("seeds")
    if isinstance(seeds, list):
        bad = [s for s in seeds if isinstance(s, bool) or not isinstance(s, int) or s < 0]
        if bad:
            errors.append(f"'seeds' must be non-negative integers, got: {bad}.")

    strategies = raw_cfg.get("strategies")
    if isinstance(strategies, list):
        valid_strategies = sorted(VALID_STRATEGIES)
        for s in strategies:
            if s not in VALID_STRATEGIES:
                errors.append(f"Unknown strategy '{s}'.{_suggest(s, valid_strategies)} Valid: {valid_strategies}")

    datasets = raw_cfg.get("datasets")
    if isinstance(datasets, list):
        try:
            known = list_dataset_ids(Path(release_dir), _optional_path(raw_cfg.get("data_config")))
        except Exception as exc:  # no network, bad pin, ... -> do not block, but say so
            known = None
            warnings.warn(f"Could not read the dataset manifest to check dataset names: {exc}")
        if known is None:
            warnings.warn("No dataset manifest available (no local release, no data_config): dataset names not checked.")
        else:
            for d in datasets:
                if d not in known:
                    errors.append(f"Unknown dataset '{d}'.{_suggest(d, known)} Valid: {sorted(known)}")

    try:
        resolve_run_suffix(raw_cfg)
    except ConfigError as exc:
        errors.append(str(exc))

    try:
        validate_tracking_config(raw_cfg.get("tracking"), SINGLE_RUN_FIELDS)
    except ConfigError as exc:
        errors.append(str(exc).replace("Invalid tracking config:\n  - ", "", 1))

    for resolver in (lambda: resolve_bins_settings(raw_cfg.get("bins")), lambda: resolve_smote_settings(raw_cfg)):
        try:
            resolver()
        except ConfigError as exc:
            errors.append(str(exc))

    try:
        resolve_spl_settings(raw_cfg.get("spl"))
    except ConfigError as exc:
        errors.append(str(exc))

    try:
        resolve_train_orders(raw_cfg.get("train_order"))
    except ConfigError as exc:
        errors.append(str(exc))

    try:
        resolve_split_spec(raw_cfg.get("split"))
    except ConfigError as exc:
        errors.append(str(exc))

    if not errors:
        conflicts = find_run_conflicts(raw_cfg)
        if conflicts:
            errors.append(
                f"runs_dir '{raw_cfg.get('runs_dir')}' already holds completed runs made with a different config; "
                "they would be skipped and keep the old results. Use another runs_dir (or delete those runs). "
                "Examples:\n      " + "\n      ".join(conflicts)
            )

    if errors:
        raise ConfigError("Invalid experiment config:\n  - " + "\n  - ".join(errors))


def _optional_path(value: object) -> Path | None:
    return Path(str(value)) if value else None


def compute_run_id(
    dataset_id: str,
    strategy: str,
    seed: int,
) -> str:
    """Generate a stable, readable run identifier."""
    return f"{dataset_id}_{strategy}_s{seed}"


_RUN_SUFFIX = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*)?")  # empty, or starting with a letter/digit


def resolve_run_suffix(raw_config: Mapping[str, Any]) -> str:
    """`tracking.run_suffix` of the config, as written (e.g. `author_arch`; empty = none).

    It is appended to every run id as `_<suffix>`, i.e. to the run directory and the W&B id, so runs of another
    configuration sit next to existing ones without touching them. At most 60 characters of letters, digits,
    `_`, `.`, `-`, starting with a letter or digit (the separating `_` is added for you).
    """
    if "run_suffix" in raw_config:
        raise ConfigError("`run_suffix` now lives in the `tracking` section: move it to `tracking.run_suffix`.")
    tracking = raw_config.get("tracking")
    suffix = (tracking.get("run_suffix") if isinstance(tracking, Mapping) else None) or ""
    if not isinstance(suffix, str) or not _RUN_SUFFIX.fullmatch(suffix) or len(suffix) > 60:
        raise ConfigError(
            "run_suffix must be at most 60 characters of letters, digits, '_', '.', '-', starting with a letter or "
            f"digit and without a leading '_' (it is added for you), got {suffix!r} in tracking.run_suffix"
        )
    return suffix


def run_id_tail(raw_config: Mapping[str, Any]) -> str:
    """What is appended to a run id: `_<run_suffix>`, or nothing when there is no suffix."""
    suffix = resolve_run_suffix(raw_config)
    return f"_{suffix}" if suffix else ""


def full_run_id(raw_config: Mapping[str, Any], dataset_id: str, strategy: str, seed: int) -> str:
    """Run id as used for the directory and the W&B id: `<dataset>_<strategy>_s<seed>[_<run_suffix>]`."""
    return compute_run_id(dataset_id, strategy, seed) + run_id_tail(raw_config)


def compute_run_fingerprint(resolved_config: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 fingerprint for a resolved run configuration."""
    canonical_json = json.dumps(resolved_config, sort_keys=True, default=str)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


def dry_run_matrix(config_path: str | Path, runs_dir_override: str | Path | None = None) -> dict[str, Any]:
    """Inspect and summarize the experiment matrix without running training."""
    raw_cfg = load_yaml_or_json_config(config_path)
    validate_matrix_config(raw_cfg)
    datasets = raw_cfg.get("datasets", [])
    strategies = raw_cfg.get("strategies", [])
    seeds = raw_cfg.get("seeds", [])
    epochs = raw_cfg.get("epochs", 5)
    runs_dir = Path(runs_dir_override or raw_cfg.get("runs_dir", "outputs/runs"))

    total_fits = len(datasets) * len(strategies) * len(seeds)
    runs_info: list[dict[str, Any]] = []

    for d in datasets:
        for s in strategies:
            for seed in seeds:
                run_id = full_run_id(raw_cfg, d, s, seed)
                run_path = runs_dir / run_id
                status_file = run_path / "status.json"
                is_completed = False
                if status_file.is_file():
                    try:
                        with open(status_file, "r", encoding="utf-8") as f:
                            sdata = json.load(f)
                            is_completed = (sdata.get("status") == "completed")
                    except Exception:
                        pass
                runs_info.append({
                    "run_id": run_id,
                    "dataset": d,
                    "strategy": s,
                    "seed": seed,
                    "completed": is_completed,
                })

    return {
        "config_file": str(config_path),
        "datasets": datasets,
        "strategies": strategies,
        "seeds": seeds,
        "epochs": epochs,
        "total_fits": total_fits,
        "completed_fits": sum(1 for r in runs_info if r["completed"]),
        "runs": runs_info,
    }


def prepare_curriculum_for_run(
    processed_train_X: np.ndarray,
    raw_train_X: np.ndarray,
    train_y: np.ndarray,
    train_ids: list[str],
    dataset_id: str,
    strategy: str,
    seed: int,
    n_levels: int = 5,
    train_order: str = "default",
    train_file_pos: np.ndarray | None = None,
    kde_grid_points: int = 1000,
    smote_settings: SmoteSettings | None = None,
    scale: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[CurriculumResult, np.ndarray, np.ndarray, list[str]]:
    """Compute geometry, partitions, optional SMOTE, and ordering for one run.

    `smote_settings` (the config section `smote`) switches oversampling on. SMOTE runs on `raw_train_X`, where the
    centroids are; `scale` (the train-fitted scaler's transform, None if there is no scaler) then brings the new
    samples into the space of `processed_train_X`, which is the training matrix that is returned. In the `default`
    density order the new SMOTE rows stay in their bin for training but do not count towards its density.

    `train_order` is `default` or `author` (the config value of the strategy's group) and is handed to the scoring.
    `train_file_pos` (position of each train row in the source file) is needed by the point strategies with
    `author`; the new SMOTE rows are put after the real ones.
    """
    # 1. Centroids and distances computed on raw features according to D04
    geom = compute_geometry(raw_train_X, train_y)

    # 2. KDE Partition
    part = partition_by_class(geom.normalized_distances, train_y, n_levels=n_levels, grid_points=kde_grid_points)

    # 3. Optional SMOTE within bins
    resampled = resample_curriculum_bins(
        X_raw=raw_train_X,
        y=train_y,
        sample_ids=train_ids,
        bin_assignments=part.bin_assignments,
        normalized_distances=geom.normalized_distances,
        centroids=geom.centroids,
        class_norms=geom.class_norms,
        dataset_id=dataset_id,
        seed=seed,
        settings=smote_settings,
    )

    # Training matrix: the real rows keep their scaled values, the new rows are scaled like the train set
    n_real = len(train_y)
    if resampled.n_synthetic == 0:
        train_X = processed_train_X.copy()
    else:
        new_rows = resampled.X[n_real:]
        if scale is not None:
            new_rows = scale(new_rows)
        train_X = np.concatenate([processed_train_X, new_rows.astype(processed_train_X.dtype)], axis=0)

    # 4. Generate curriculum ordering
    source_positions = None
    if train_file_pos is not None:
        n_new = len(resampled.sample_ids) - n_real
        source_positions = np.concatenate([train_file_pos, np.arange(n_new) + (train_file_pos.max() + 1 if n_real else 0)])
    curr_result = create_curriculum(
        strategy=strategy,
        sample_ids=resampled.sample_ids,
        normalized_distances=resampled.normalized_distances,
        bin_assignments=resampled.bin_assignments,
        seed=seed,
        resampling_report=resampled.resampling_report,
        train_order=train_order,
        labels=resampled.y,
        source_positions=source_positions,
        is_synthetic=np.arange(len(resampled.y)) >= n_real,  # the new SMOTE rows come after the real ones
    )

    return curr_result, train_X, resampled.y, resampled.sample_ids


def get_dataset_bundle_smart(
    dataset_id: str,
    raw_config: Mapping[str, Any],
    release_dir: str | Path = "hf_release",
) -> DatasetBundle:
    """Load dataset bundle: the authors' ensemble files (`author_dataset: true`), else local release, else HF config."""
    if raw_config.get("author_dataset"):
        return load_author_bundle(dataset_id, raw_config.get("author_data_dir"))
    rel_path = Path(release_dir)
    if (rel_path / "manifest.json").is_file():
        return load_dataset_from_release(rel_path, dataset_id)
    
    data_cfg_path = raw_config.get("data_config")
    if data_cfg_path and Path(data_cfg_path).is_file():
        return load_dataset_from_hf(Path(data_cfg_path), dataset_id)

    raise FileNotFoundError(
        f"Cannot find dataset source for '{dataset_id}'. Checked {rel_path} and data_config."
    )


# `train_order` in the config: which data order each strategy group uses.
#   default = the group's own pipeline (seeded permutation for no_curriculum, rows sorted by distance inside a bin)
#   author = the authors' order: rows of the same class contiguous (internally "class_blocks")
#   shuffle = group no_curriculum only: the default order, reshuffled every epoch (seeded by (seed, epoch)).
#             Only the strategy `no_curriculum` reshuffles; `self_paced`, in the same group, runs as `default`.
ORDER_GROUPS = ("no_curriculum", "curriculum_density", "curriculum_point")
SHUFFLE_ORDER = "shuffle"
GROUP_ORDER_SOURCES = {
    "no_curriculum": (*ORDER_SOURCES, SHUFFLE_ORDER),
    "curriculum_density": ORDER_SOURCES,
    "curriculum_point": ORDER_SOURCES,
}
STRATEGY_ORDER_GROUP = {
    "no_curriculum": "no_curriculum",
    "self_paced": "no_curriculum",
    "ddcl_density": "curriculum_density",
    "sp_ddcl_density": "curriculum_density",
    "ddcl_point": "curriculum_point",
    "sp_ddcl_point": "curriculum_point",
}
_LEGACY_TRAIN_ORDER = {"split": "default", "class_blocks": "author"}  # scalar spellings used before per-group orders


def resolve_train_orders(value: Any) -> dict[str, str]:
    """Normalise config `train_order` into {no_curriculum|curriculum_density|curriculum_point: default|author}.

    The group `no_curriculum` also accepts `shuffle`. Accepts a mapping (missing groups default to `default`) or a
    single value for every group (`default`, `author`, or the legacy `split` / `class_blocks`). Raises ConfigError
    on anything else.
    """
    if value is None:
        return {g: "default" for g in ORDER_GROUPS}
    if isinstance(value, str):
        source = _LEGACY_TRAIN_ORDER.get(value, value)
        if source not in ORDER_SOURCES:
            valid = [*ORDER_SOURCES, *_LEGACY_TRAIN_ORDER]
            raise ConfigError(f"Unknown train_order '{value}'.{_suggest(value, valid)} Valid: {valid}")
        return {g: source for g in ORDER_GROUPS}
    if isinstance(value, Mapping):
        errors = []
        for key in value:
            if key not in ORDER_GROUPS:
                errors.append(f"Unknown train_order key '{key}'.{_suggest(key, list(ORDER_GROUPS))} Valid: {list(ORDER_GROUPS)}")
        for key, source in value.items():
            valid = GROUP_ORDER_SOURCES.get(key)
            if valid is not None and source not in valid:
                errors.append(f"Unknown train_order.{key} '{source}'.{_suggest(source, list(valid))} Valid: {list(valid)}")
        if errors:
            raise ConfigError("\n  - ".join(errors))
        return {g: value.get(g, "default") for g in ORDER_GROUPS}
    raise ConfigError(f"train_order must be a mapping or one of {list(ORDER_SOURCES)}, got {value!r}")


DEFAULT_N_LEVELS = 5
DEFAULT_KDE_GRID_POINTS = 1000
DENSITY_STRATEGIES = frozenset({"ddcl_density", "sp_ddcl_density"})
BINS_KEYS = ("n_levels", "kde_grid_points")
SMOTE_KEYS = ("enabled", "method", "k_neighbors", "bins_ratio", "classes", "target")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def resolve_bins_settings(bins_cfg: Mapping[str, Any] | None) -> tuple[int, int]:
    """(n_levels, kde_grid_points) from the `bins` section; ConfigError on unknown keys or bad values."""
    bins_cfg = bins_cfg or {}
    if not isinstance(bins_cfg, Mapping):
        raise ConfigError(f"'bins' must be a mapping, got {bins_cfg!r}")
    errors = [
        f"Unknown bins key '{k}'.{_suggest(k, list(BINS_KEYS))} Valid: {list(BINS_KEYS)}" for k in bins_cfg if k not in BINS_KEYS
    ]
    n_levels = bins_cfg.get("n_levels", DEFAULT_N_LEVELS)
    grid = bins_cfg.get("kde_grid_points", DEFAULT_KDE_GRID_POINTS)
    if not _is_int(n_levels) or n_levels < 1:
        errors.append(f"bins.n_levels must be an integer >= 1, got {n_levels!r}")
    if not _is_int(grid) or grid < 10:
        errors.append(f"bins.kde_grid_points must be an integer >= 10, got {grid!r}")
    if errors:
        raise ConfigError("\n  - ".join(errors))
    return int(n_levels), int(grid)


def resolve_smote_settings(raw_config: Mapping[str, Any]) -> SmoteSettings | None:
    """SmoteSettings from the `smote` section, or None when `smote.enabled` is false/absent."""
    smote_cfg = raw_config.get("smote") or {}
    if not isinstance(smote_cfg, Mapping):
        raise ConfigError(f"'smote' must be a mapping, got {smote_cfg!r}")
    errors = [
        f"Unknown smote key '{k}'.{_suggest(k, list(SMOTE_KEYS))} Valid: {list(SMOTE_KEYS)}" for k in smote_cfg if k not in SMOTE_KEYS
    ]
    enabled = smote_cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        errors.append(f"smote.enabled must be true or false, got {enabled!r}")
    defaults = SmoteSettings()
    method = smote_cfg.get("method", defaults.method)
    if method not in SMOTE_METHODS:
        errors.append(f"Unknown smote.method '{method}'.{_suggest(method, list(SMOTE_METHODS))} Valid: {list(SMOTE_METHODS)}")
    k = smote_cfg.get("k_neighbors", defaults.k_neighbors)
    if not _is_int(k) or k < 1:
        errors.append(f"smote.k_neighbors must be an integer >= 1, got {k!r}")
    ratio = smote_cfg.get("bins_ratio", defaults.bins_ratio)
    if not _is_number(ratio) or not 0 < ratio <= 1:
        errors.append(f"smote.bins_ratio must be a number in (0, 1], got {ratio!r}")
    classes = smote_cfg.get("classes", defaults.classes)
    if classes not in SMOTE_CLASSES:
        errors.append(f"Unknown smote.classes '{classes}'.{_suggest(classes, list(SMOTE_CLASSES))} Valid: {list(SMOTE_CLASSES)}")
    target = smote_cfg.get("target", defaults.target)
    if not (target == "majority" or (_is_number(target) and 0 < target <= 1)):
        errors.append(f"smote.target must be 'majority' or a number in (0, 1], got {target!r}")
    if errors:
        raise ConfigError("\n  - ".join(errors))
    if not enabled:
        return None
    return SmoteSettings(
        method=method, k_neighbors=int(k), bins_ratio=float(ratio), classes=classes,
        target=target if target == "majority" else float(target),
    )


SPL_ALGORITHMS = ("default", "author")
SPL_STRATEGIES = frozenset({"self_paced", "sp_ddcl_density", "sp_ddcl_point"})
_AUTHOR_WARMUP_EPOCHS = 10  # epoch index > 9 enables the threshold in the authors' callback (custom_callback.py:57)
# Tags stored in resolved_config["pace_policy"] for the non-default combinations; the SPL variant scripts of the
# gap analysis already used them, so runs made from the config and by those scripts have the same fingerprint.
_SPL_TAGS = {
    ("default", _AUTHOR_WARMUP_EPOCHS): "warmup_then_group_v1",
    ("author", 0): "author_nowarmup_v1",
    ("author", _AUTHOR_WARMUP_EPOCHS): "author_intended_v1",
}
# `replay_easy_then_union_v1` lost its `_v1`; configs and saved runs (resolved_config.json) that still use the old
# name are read as the new one, so they keep working and are not reported as a config change.
_LEGACY_PACE_POLICIES = {"replay_easy_then_union_v1": "replay_easy_then_union"}


def _canonical_pace_policy(value: Any) -> Any:
    return _LEGACY_PACE_POLICIES.get(value, value)


def resolve_spl_settings(spl_cfg: Mapping[str, Any] | None) -> tuple[str, int]:
    """Return (algorithm, warmup_epochs) from the `spl` section; ConfigError on invalid values.

    algorithm: how hard batches come back. `default` = the group's SPL, `author` = the authors' intended SPL
    (Custom_Callback, bugs removed). It does NOT include a warm-up.
    warmup_epochs: plain epochs before SPL starts, independent of the algorithm; defaults to 0.
    """
    spl_cfg = spl_cfg or {}
    algorithm = str(spl_cfg.get("algorithm", "default"))
    if algorithm not in SPL_ALGORITHMS:
        raise ConfigError(
            f"Unknown spl.algorithm '{algorithm}'.{_suggest(algorithm, list(SPL_ALGORITHMS))} Valid: {list(SPL_ALGORITHMS)}"
        )
    warmup = spl_cfg.get("warmup_epochs")
    if warmup is None:
        return algorithm, 0
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ConfigError(f"spl.warmup_epochs must be a non-negative integer, got {warmup!r}")
    return algorithm, warmup


def resolve_run_settings(raw_config: Mapping[str, Any], dataset_id: str, strategy: str) -> dict[str, Any]:
    """Everything the config decides about one run of `dataset_id`, validated.

    `fields` is the config-derived part of the run's resolved_config (and fingerprint). Settings that
    equal the historical default (train_order, optimizer betas/eps, the 64-32 network) are left out of it,
    so the fingerprints of runs made before those options existed do not change.
    """
    if strategy not in STRATEGY_ORDER_GROUP:
        raise ConfigError(f"Unknown strategy '{strategy}'. Valid: {sorted(STRATEGY_ORDER_GROUP)}")
    order_source = resolve_train_orders(raw_config.get("train_order"))[STRATEGY_ORDER_GROUP[strategy]]
    shuffle_each_epoch = order_source == SHUFFLE_ORDER and strategy == "no_curriculum"
    if order_source == SHUFFLE_ORDER:
        order_source = "default"  # the base order handed to the scoring; reshuffling happens in the training loop
    # name recorded in resolved_config (and the fingerprint)
    if shuffle_each_epoch:
        train_order = SHUFFLE_ORDER
    else:
        train_order = "class_blocks" if order_source == "author" else "split"

    opt = resolve_optimizer_config(raw_config.get("optimizer"))
    spl_cfg = raw_config.get("spl", {})
    fields: dict[str, Any] = {
        "epochs": int(raw_config.get("epochs", 5)),
        "batch_size": int(raw_config.get("batch_size", 32)),
        "learning_rate": opt["lr"],
        "weight_decay": opt["weight_decay"],
        "lambda_init": float(spl_cfg.get("lambda_initial", 0.4)),
        "lambda_max": float(spl_cfg.get("lambda_max", 0.6)),
        "lambda_growth": float(spl_cfg.get("growth", 1.1)),
        "pace_policy": _canonical_pace_policy(str(raw_config.get("pace_policy", "replay_easy_then_union"))),
    }
    replay_policy = fields["pace_policy"]  # replay rule of the group's SPL (the legacy top-level key)
    spl_algorithm, warmup_epochs = resolve_spl_settings(spl_cfg)
    if strategy not in SPL_STRATEGIES:
        spl_algorithm, warmup_epochs = "default", 0  # the SPL options do not touch non-SPL strategies
    elif (spl_algorithm, warmup_epochs) != ("default", 0):
        fields["pace_policy"] = _SPL_TAGS.get((spl_algorithm, warmup_epochs), f"{spl_algorithm}_warmup{warmup_epochs}_v1")
    if train_order != "split":
        fields["train_order"] = train_order
    split_spec = resolve_split_spec(raw_config.get("split"))
    if not split_spec.is_default:
        fields["split"] = split_spec.as_record()  # recorded only when it differs from the historical 70/20/10 stratified
    n_levels, kde_grid_points = resolve_bins_settings(raw_config.get("bins"))
    smote_settings = resolve_smote_settings(raw_config)
    if smote_settings is not None:
        fields["smote"] = smote_settings.as_record()
    if (n_levels, kde_grid_points) != (DEFAULT_N_LEVELS, DEFAULT_KDE_GRID_POINTS) and (
        smote_settings is not None or strategy in DENSITY_STRATEGIES
    ):
        # recorded only where the bins matter (density order, or oversampling) and differ from the defaults
        fields["bins"] = {"n_levels": n_levels, "kde_grid_points": kde_grid_points}
    default_opt = OPTIMIZER_DEFAULTS["adam"]
    if (opt["name"], opt["betas"], opt["eps"]) != ("adam", default_opt["betas"], default_opt["eps"]):
        fields["optimizer"] = {"name": opt["name"], "betas": opt["betas"], "eps": opt["eps"]}

    # Architecture file (config key `architecture`). Without it the legacy MLP 64-32 is built via create_mlp_model.
    arch_layers = None
    arch_name = "default"
    if raw_config.get("architecture"):
        if create_mlp_model is not _ORIGINAL_CREATE_MLP_MODEL:
            raise ConfigError(
                "The config sets `architecture` but runner.create_mlp_model has been replaced (monkey-patched), "
                "so the architecture file would be silently ignored. Remove `architecture` from the config "
                "or stop patching the model factory."
            )
        architecture = load_architecture(raw_config["architecture"])
        arch_layers = layers_for_dataset(architecture, dataset_id)
        arch_name = architecture["name"]
        if tuple(arch_layers) != DEFAULT_LAYERS:
            fields["architecture"] = architecture_record(architecture["name"], arch_layers)

    return {
        "train_order": train_order,
        "order_source": order_source,
        "shuffle_each_epoch": shuffle_each_epoch,
        "epochs": fields["epochs"],
        "batch_size": fields["batch_size"],
        "lambda_init": fields["lambda_init"],
        "lambda_max": fields["lambda_max"],
        "lambda_growth": fields["lambda_growth"],
        "pace_policy": replay_policy,
        "spl_algorithm": spl_algorithm,
        "warmup_epochs": warmup_epochs,
        "arch_layers": arch_layers,
        "n_levels": n_levels,
        "kde_grid_points": kde_grid_points,
        "smote_settings": smote_settings,
        "fields": fields,
        # what tracking.auto_tags / tracking.run_name can show for this run (see tracking.SINGLE_RUN_FIELDS)
        "tag_info": {
            "architecture": arch_name,
            "train_order": SHUFFLE_ORDER if shuffle_each_epoch else order_source,
            "spl_algorithm": spl_algorithm,
            "warmup_epochs": warmup_epochs,
            "optimizer": opt["name"],
            "learning_rate": opt["lr"],
            "epochs": fields["epochs"],
            "batch_size": fields["batch_size"],
        },
    }


def find_run_conflicts(raw_config: Mapping[str, Any], limit: int = 5) -> list[str]:
    """Completed runs already in `runs_dir` that were made with a different config than `raw_config`.

    The run id (`<dataset>_<strategy>_s<seed>`) does not contain train_order, architecture, epochs...,
    so changing one of them while keeping `runs_dir` would make the runner skip those runs as
    "already completed" and silently keep the old results. Returns up to `limit` descriptions.
    """
    runs_dir = raw_config.get("runs_dir")
    if not runs_dir or not Path(runs_dir).is_dir():
        return []
    conflicts: list[str] = []
    expected_by_dataset: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset_id in raw_config.get("datasets") or []:
        for strategy in raw_config.get("strategies") or []:
            for seed in raw_config.get("seeds") or []:
                run_path = Path(runs_dir) / full_run_id(raw_config, dataset_id, strategy, seed)
                try:
                    if json.loads((run_path / "status.json").read_text(encoding="utf-8")).get("status") != "completed":
                        continue
                    saved = json.loads((run_path / "resolved_config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if (dataset_id, strategy) not in expected_by_dataset:
                    try:
                        expected_by_dataset[(dataset_id, strategy)] = resolve_run_settings(
                            raw_config, dataset_id, strategy
                        )["fields"]
                    except ConfigError:
                        return conflicts  # reported by the other checks
                expected = expected_by_dataset[(dataset_id, strategy)]
                for key in sorted(set(expected) | {"train_order", "optimizer", "architecture", "bins", "smote", "split"}):
                    saved_value = saved.get(key)
                    if key == "pace_policy":
                        saved_value = _canonical_pace_policy(saved_value)
                    if saved_value != expected.get(key):
                        conflicts.append(
                            f"{run_path.name}: saved {key}={saved.get(key)!r}, config says {expected.get(key)!r}"
                        )
                        break
                if len(conflicts) >= limit:
                    return conflicts
    return conflicts


def execute_single_run(
    raw_config: Mapping[str, Any],
    dataset_id: str,
    strategy: str,
    seed: int,
    runs_dir: str | Path = "outputs/runs",
    splits_dir: str | Path = "outputs/splits",
    release_dir: str | Path = "hf_release",
    resume: bool = False,
    init_seed: int | None = None,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one specific run of the experiment matrix.

    init_seed: seed of the weight initialisation only (default: `seed`). Curriculum order, SMOTE and the global
    RNG keep using `seed`. extra_fields: added to resolved_config (hence to the fingerprint), e.g. to record an
    ensemble member's own init seed or split.
    """
    runs_dir = Path(runs_dir)
    splits_dir = Path(splits_dir)

    run_id = full_run_id(raw_config, dataset_id, strategy, seed)
    run_path = runs_dir / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    status_file = run_path / "status.json"

    # Idempotence check
    if not resume and status_file.is_file():
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                sdata = json.load(f)
                if sdata.get("status") == "completed":
                    return {"run_id": run_id, "status": "skipped_already_completed"}
        except Exception:
            pass

    # Setup deterministic seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load dataset bundle
    ds_bundle = get_dataset_bundle_smart(dataset_id, raw_config, release_dir=release_dir)

    # Load the split of (dataset, seed, config `split:`); drawn and cached under splits_dir when not there yet
    split_bundle = get_or_create_split(ds_bundle, seed, resolve_split_spec(raw_config.get("split")), splits_dir)

    settings = resolve_run_settings(raw_config, dataset_id, strategy)
    epochs, batch_size = settings["epochs"], settings["batch_size"]
    lambda_init, lambda_max, lambda_growth = settings["lambda_init"], settings["lambda_max"], settings["lambda_growth"]
    pace_policy = settings["pace_policy"]
    spl_algorithm, warmup_epochs = settings["spl_algorithm"], settings["warmup_epochs"]
    arch_layers = settings["arch_layers"]

    # Preprocess split (StandardScaler fit on train only!)
    processed = prepare_processed_split(ds_bundle, split_bundle)

    resolved_config = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "strategy": strategy,
        "seed": seed,
        **settings["fields"],
        "data_revision": ds_bundle.data_revision,
        "manifest_hash": ds_bundle.manifest_hash,
        "dataset_fingerprint": split_bundle.dataset_fingerprint,
    }
    if extra_fields:
        resolved_config.update(extra_fields)
    run_fp = compute_run_fingerprint(resolved_config)

    # Save resolved config
    with open(run_path / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(resolved_config, f, indent=2, sort_keys=True)

    curr_res, final_X_train, final_y_train, final_train_ids = prepare_curriculum_for_run(
        processed_train_X=processed.X_train_scaled,
        raw_train_X=processed.X_train_raw,
        train_y=processed.y_train,
        train_ids=processed.train_ids,
        dataset_id=dataset_id,
        strategy=strategy,
        seed=seed,
        train_order=settings["order_source"],
        train_file_pos=processed.train_file_pos,
        n_levels=settings["n_levels"],
        kde_grid_points=settings["kde_grid_points"],
        smote_settings=settings["smote_settings"],
        scale=(processed.scaler.transform if processed.scaler is not None else None),
    )

    batches = create_curriculum_batches(
        X_train=final_X_train,
        y_train=final_y_train,
        train_ids=final_train_ids,
        curriculum_result=curr_res,
        batch_size=batch_size,
    )

    # Create MLP model
    model_seed = seed if init_seed is None else init_seed
    if arch_layers is not None:
        model = create_layerwise_mlp(
            input_dim=processed.X_train_scaled.shape[1],
            num_classes=ds_bundle.n_classes,
            layers=arch_layers,
            seed=model_seed,
        )
    else:
        model = create_mlp_model(
            input_dim=processed.X_train_scaled.shape[1],
            num_classes=ds_bundle.n_classes,
            hidden_dims=(64, 32),
            dropout_rate=0.0,
            seed=model_seed,
        )
    optimizer = build_optimizer(model.parameters(), raw_config.get("optimizer"))

    # Tracking
    tracking_cfg = raw_config.get("tracking", {})
    run_info = {
        **settings["tag_info"], "dataset": dataset_id, "strategy": strategy, "seed": seed,
        "run_id": run_id, "suffix": resolve_run_suffix(raw_config),
    }
    wandb_mode = tracking_cfg.get("mode", "offline")
    tracker = ExperimentTracker(
        run_dir=run_path,
        config=resolved_config,
        wandb_mode=wandb_mode,
        wandb_project=tracking_cfg.get("project") or DEFAULT_WANDB_PROJECT,
        tags=build_run_tags(tracking_cfg, dataset_id, strategy, run_info),
        wandb_name=format_run_name(tracking_cfg.get("run_name"), run_info),
    )

    start_time = time.time()

    # Full training loop
    trained_model, history = train_dddcl_model(
        model=model,
        optimizer=optimizer,
        batches=batches,
        strategy=strategy,
        epochs=epochs,
        X_val=processed.X_val_scaled,
        y_val=processed.y_val,
        num_classes=ds_bundle.n_classes,
        lambda_init=lambda_init,
        lambda_max=lambda_max,
        lambda_growth=lambda_growth,
        pace_policy=pace_policy,
        spl_algorithm=spl_algorithm,
        warmup_epochs=warmup_epochs,
        run_fingerprint=run_fp,
        checkpoint_dir=run_path,
        checkpoint_freq=1,
        tracker=tracker,
        resume=resume,
        shuffle_seed=seed if settings["shuffle_each_epoch"] else None,
    )

    duration = time.time() - start_time
    tracker.finish()

    # Final Test Split Evaluation (Single pass only!)
    test_loss, test_metrics = evaluate_dataset(
        model=trained_model,
        X=processed.X_test_scaled,
        y=processed.y_test,
        num_classes=ds_bundle.n_classes,
    )

    # Predictions CSV
    test_preds = trained_model.predict(processed.X_test_scaled)
    test_probs = trained_model.predict_proba(processed.X_test_scaled)
    save_predictions_csv(
        filepath=run_path / "predictions.csv",
        row_ids=processed.test_ids,
        y_true=processed.y_test.tolist(),
        y_pred=test_preds.tolist(),
        y_prob=test_probs,
    )

    # Metrics summary
    final_metrics_summary = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "strategy": strategy,
        "seed": seed,
        "duration_seconds": duration,
        "final_epoch": epochs,
        "test_loss": test_loss,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_per_class_recall": test_metrics["per_class_recall"],
        "test_confusion_matrix": test_metrics["confusion_matrix"],
        "last_epoch_train_loss": history[-1]["train_loss"] if history else None,
        "last_epoch_val_accuracy": history[-1]["val_accuracy"] if history else None,
        "total_optimizer_steps": history[-1]["total_optimizer_steps"] if history else 0,
        "total_sample_exposures": history[-1]["total_sample_exposures"] if history else 0,
    }
    save_metrics_json(run_path / "metrics.json", final_metrics_summary)

    # Write completion status
    with open(status_file, "w", encoding="utf-8") as f:
        json.dump({
            "status": "completed",
            "run_id": run_id,
            "run_fingerprint": run_fp,
            "completed_at": time.time(),
            "duration_seconds": duration,
        }, f, indent=2)

    return final_metrics_summary


def run_experiment_matrix(
    config_path: str | Path,
    dry_run: bool = False,
    resume: bool = False,
    runs_dir: str | Path = "outputs/runs",
    splits_dir: str | Path = "outputs/splits",
    release_dir: str | Path = "hf_release",
) -> dict[str, Any]:
    """Run full experiment matrix according to configuration."""
    raw_cfg = load_yaml_or_json_config(config_path)
    validate_matrix_config(raw_cfg, release_dir=release_dir)
    actual_runs_dir = Path(raw_cfg.get("runs_dir", runs_dir))

    if dry_run:
        return dry_run_matrix(config_path, runs_dir_override=actual_runs_dir)

    datasets = raw_cfg.get("datasets", [])
    strategies = raw_cfg.get("strategies", [])
    seeds = raw_cfg.get("seeds", [])

    results: list[dict[str, Any]] = []

    for d in datasets:
        for s in strategies:
            for seed in seeds:
                res = execute_single_run(
                    raw_config=raw_cfg,
                    dataset_id=d,
                    strategy=s,
                    seed=seed,
                    runs_dir=actual_runs_dir,
                    splits_dir=splits_dir,
                    release_dir=release_dir,
                    resume=resume,
                )
                results.append(res)

    return {
        "config_file": str(config_path),
        "total_runs": len(results),
        "results": results,
    }
