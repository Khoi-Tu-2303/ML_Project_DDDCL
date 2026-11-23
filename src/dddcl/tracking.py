"""Experiment tracking module for DDDCL.

Follows protocols from docs/11_TRACKING_REPORTS.md:
- Local JSONL trace logging (outputs/runs/<run_id>/trace.jsonl).
- Graceful Weights & Biases (W&B) integration with strict config allowlist.
- Offline/disabled fallback when W&B credentials or network are absent.
- Preserves reproducibility without leaking secrets or environment variables.
"""

from __future__ import annotations

import json
from pathlib import Path
import string
import time
from typing import Any, Mapping, Sequence

from .errors import ConfigError

DEFAULT_WANDB_PROJECT = "dynamic-ddcl"


# Fields a run can put in its W&B tags (`tracking.auto_tags`) and in its W&B display name (`tracking.run_name`).
# `dataset` and `strategy` become bare tags (as they always were); every other field becomes `field:value`.
SINGLE_RUN_FIELDS = (
    "dataset", "strategy", "seed", "architecture", "train_order", "spl_algorithm", "warmup_epochs",
    "optimizer", "learning_rate", "epochs", "batch_size",
)
# An ensemble run: `strategy` is the ensemble name; the per-strategy fields do not apply, the protocol flags do.
ENSEMBLE_RUN_FIELDS = (
    "dataset", "strategy", "seed", "architecture", "optimizer", "learning_rate", "epochs",
    "batch_size", "author_dataset", "independent_init", "independent_split",
    "tie_break", "nn_strategy", "svm_c", "svm_kernel", "svm_gamma", "svm_scaler", "svm_train_rows", "svm_test_scaling",
)
DEFAULT_AUTO_TAGS = ("dataset", "strategy")
TRACKING_KEYS = ("mode", "project", "tags", "auto_tags", "run_name", "run_suffix")
WANDB_MODES = ("online", "offline", "disabled")


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_run_tags(
    tracking_cfg: Mapping[str, Any] | None,
    dataset_id: str,
    strategy: str,
    info: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build the W&B tag list for one run.

    Static tags (lab, stage, experiment type) come from ``tracking.tags`` in the config. Then come the automatic tags
    named in ``tracking.auto_tags`` (default: dataset and strategy): ``dataset`` and ``strategy`` are bare tags, every
    other field is ``field:value`` taken from `info` (e.g. ``architecture:author``, ``warmup_epochs:10``).
    Order is kept and duplicates removed.
    """
    cfg = tracking_cfg or {}
    names = cfg.get("auto_tags")
    names = DEFAULT_AUTO_TAGS if names is None else names
    info = info or {}
    automatic: list[str] = []
    for name in names:
        if name == "dataset":
            automatic.append(dataset_id)
        elif name == "strategy":
            automatic.append(strategy)
        elif name in info:
            automatic.append(f"{name}:{_text(info[name])}")
    tags: list[str] = []
    for tag in [*list(cfg.get("tags") or []), *automatic]:
        tag = str(tag)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def format_run_name(template: str | None, fields: Mapping[str, Any]) -> str | None:
    """W&B display name from ``tracking.run_name`` (e.g. ``{dataset}_{strategy}_s{seed}``); None if unset.

    The run suffix (``fields["suffix"]``) is appended automatically as ``_<suffix>`` when it is not empty, so the
    name follows the run id; the template itself never mentions it.
    """
    if not template:
        return None
    try:
        name = template.format(**{k: _text(v) for k, v in fields.items() if k not in ("suffix", "run_id")})
    except (KeyError, IndexError, ValueError) as exc:
        raise ConfigError(f"tracking.run_name '{template}' cannot be filled: {exc!r}") from exc
    suffix = fields.get("suffix")
    return f"{name}_{suffix}" if suffix else name


def validate_tracking_config(
    tracking_cfg: Mapping[str, Any] | None,
    fields: Sequence[str] = SINGLE_RUN_FIELDS,
) -> None:
    """Check the `tracking` section; ConfigError listing every problem (unknown keys, tag fields, name placeholders)."""
    import difflib

    if tracking_cfg is None:
        return
    errors: list[str] = []

    def hint(name: str, valid: Sequence[str]) -> str:
        close = difflib.get_close_matches(str(name), list(valid), n=1)
        return f" Did you mean '{close[0]}'?" if close else ""

    if not isinstance(tracking_cfg, Mapping):
        raise ConfigError(f"'tracking' must be a mapping, got {tracking_cfg!r}")
    for key in tracking_cfg:
        if key not in TRACKING_KEYS:
            errors.append(f"Unknown tracking key '{key}'.{hint(key, TRACKING_KEYS)} Valid: {list(TRACKING_KEYS)}")
    mode = tracking_cfg.get("mode", "offline")
    if str(mode).lower() not in WANDB_MODES:
        errors.append(f"Unknown tracking.mode '{mode}'.{hint(mode, WANDB_MODES)} Valid: {list(WANDB_MODES)}")
    tags = tracking_cfg.get("tags")
    if tags is not None and (not isinstance(tags, list) or not all(isinstance(t, str) for t in tags)):
        errors.append(f"tracking.tags must be a list of strings, got {tags!r}")
    auto = tracking_cfg.get("auto_tags")
    if auto is not None:
        if not isinstance(auto, list):
            errors.append(f"tracking.auto_tags must be a list of field names, got {auto!r}")
        else:
            for name in auto:
                if name not in fields:
                    errors.append(f"Unknown tracking.auto_tags field '{name}'.{hint(name, fields)} Valid: {list(fields)}")
            dup = sorted({n for n in auto if auto.count(n) > 1}, key=str)
            if dup:
                errors.append(f"tracking.auto_tags has duplicated entries: {dup}")
    template = tracking_cfg.get("run_name")
    if template is not None:
        valid = list(fields)
        try:
            used = [name for _, name, _, _ in string.Formatter().parse(str(template)) if name]
        except ValueError as exc:
            used, _ = [], errors.append(f"tracking.run_name '{template}' is not a valid template: {exc}")
        for name in used:
            if name in ("suffix", "run_id"):
                errors.append(
                    f"Placeholder '{{{name}}}' is not allowed in tracking.run_name: the run suffix is appended "
                    "automatically as _<suffix> when `run_suffix` is set."
                )
            elif name not in valid:
                errors.append(f"Unknown placeholder '{{{name}}}' in tracking.run_name.{hint(name, valid)} Valid: {valid}")
    if errors:
        raise ConfigError("Invalid tracking config:\n  - " + "\n  - ".join(errors))


# Explicit allowed config keys to prevent leaking sensitive environment variables
CONFIG_ALLOWLIST = {
    "dataset_id",
    "strategy",
    "seed",
    "batch_size",
    "epochs",
    "learning_rate",
    "weight_decay",
    "hidden_dims",
    "dropout_rate",
    "activation",
    "lambda_init",
    "lambda_max",
    "lambda_growth",
    "pace_policy",
    "partition_n_bins",
    "data_revision",
    "manifest_hash",
    "dataset_fingerprint",
    "split_seed",
    "run_id",
}


def filter_config_for_tracking(config: Mapping[str, Any]) -> dict[str, Any]:
    """Filter config dictionary against explicit allowlist."""
    filtered: dict[str, Any] = {}
    for k, v in config.items():
        if k in CONFIG_ALLOWLIST or not str(k).startswith("_"):
            # Ensure value is JSON serializable
            try:
                json.dumps(v)
                filtered[k] = v
            except (TypeError, OverflowError):
                filtered[k] = str(v)
    return filtered


class ExperimentTracker:
    """Unified local and optional remote experiment tracker.
    
    Parameters
    ----------
    run_dir : str | Path
        Directory where local traces and artifacts will be saved.
    config : Mapping[str, Any]
        Resolved experiment configuration.
    wandb_mode : str, default='offline'
        Mode for W&B tracking: 'online', 'offline', or 'disabled'.
    wandb_project : str, default='dynamic-ddcl'
        One shared project for the whole course work (see docs/11_TRACKING_REPORTS.md).
    tags : Sequence[str] | None, default=None
        Labels attached to the W&B run (lab, stage, dataset, strategy, experiment type).
    wandb_name : str | None, default=None
        W&B display name of the run (None: W&B picks one). The W&B id is always the run id.
    """

    def __init__(
        self,
        run_dir: str | Path,
        config: Mapping[str, Any],
        wandb_mode: str = "offline",
        wandb_project: str = DEFAULT_WANDB_PROJECT,
        tags: Sequence[str] | None = None,
        wandb_name: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.run_dir / "trace.jsonl"
        self.config = filter_config_for_tracking(config)
        self.wandb_mode = wandb_mode.lower()
        self.wandb_project = wandb_project
        self.tags = list(tags) if tags else []
        self.wandb_name = wandb_name

        self._wandb_run = None
        self._wandb_url: str | None = None
        self._init_wandb()

    def _init_wandb(self) -> None:
        """Initialize W&B session if enabled and installed."""
        if self.wandb_mode == "disabled":
            self._write_wandb_url("disabled")
            return

        try:
            import wandb
            run_id = str(self.config.get("run_id", "run"))
            self._wandb_run = wandb.init(
                project=self.wandb_project,
                id=run_id,
                name=self.wandb_name,
                resume="allow",
                tags=self.tags or None,
                mode=self.wandb_mode,
                config=self.config,
                dir=str(self.run_dir),
            )
            if self._wandb_run and hasattr(self._wandb_run, "url"):
                self._wandb_url = self._wandb_run.url
                self._write_wandb_url(self._wandb_url or self.wandb_mode)
            else:
                self._write_wandb_url(self.wandb_mode)
        except Exception:
            # Fallback to local only
            self._wandb_run = None
            self._write_wandb_url("fallback_local_error")

    def _write_wandb_url(self, content: str) -> None:
        """Write W&B URL or tracking status to file."""
        url_file = self.run_dir / "wandb_url.txt"
        with open(url_file, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")

    def log_epoch(self, epoch_data: dict[str, Any]) -> None:
        """Log epoch-level metrics to JSONL trace and W&B."""
        record = dict(epoch_data)
        record["timestamp"] = time.time()

        # Write to local JSONL
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

        # Log to W&B if active
        if self._wandb_run is not None:
            try:
                # W&B prefers clean scalar values
                wb_dict = {
                    k: v for k, v in record.items()
                    if isinstance(v, (int, float, str, bool))
                }
                self._wandb_run.log(wb_dict, step=record.get("epoch"))
            except Exception:
                pass

    def log_summary(self, summary: Mapping[str, Any]) -> None:
        """Record final scalar results on the W&B run summary (no-op when W&B is off)."""
        if self._wandb_run is None:
            return
        try:
            scalars = {
                k: v for k, v in summary.items()
                if isinstance(v, (int, float, str, bool))
            }
            self._wandb_run.summary.update(scalars)
        except Exception:
            pass

    def finish(self) -> None:
        """Finalize tracking session."""
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
            self._wandb_run = None

    @property
    def wandb_url(self) -> str | None:
        """Return the active W&B URL if online."""
        return self._wandb_url

