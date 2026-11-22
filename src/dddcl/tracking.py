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
import time
from typing import Any, Mapping, Sequence

DEFAULT_WANDB_PROJECT = "dynamic-ddcl"


def build_run_tags(
    tracking_cfg: Mapping[str, Any] | None,
    dataset_id: str,
    strategy: str,
) -> list[str]:
    """Build the W&B tag list for one run.

    Static tags (lab, stage, experiment type) come from ``tracking.tags`` in the config.
    The dataset and strategy tags are added per run. Order is kept and duplicates removed.
    """
    static_tags = list((tracking_cfg or {}).get("tags") or [])
    tags: list[str] = []
    for tag in [*static_tags, dataset_id, strategy]:
        tag = str(tag)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


# Explicit allowed config keys to prevent leaking sensitive environment variables
CONFIG_ALLOWLIST = {
    "dataset_id",
    "protocol_id",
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
    "smote_policy",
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
    """

    def __init__(
        self,
        run_dir: str | Path,
        config: Mapping[str, Any],
        wandb_mode: str = "offline",
        wandb_project: str = DEFAULT_WANDB_PROJECT,
        tags: Sequence[str] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.run_dir / "trace.jsonl"
        self.config = filter_config_for_tracking(config)
        self.wandb_mode = wandb_mode.lower()
        self.wandb_project = wandb_project
        self.tags = list(tags) if tags else []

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

