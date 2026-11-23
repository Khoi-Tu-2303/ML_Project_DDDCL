"""
Data pipeline components for DDDCL.
Handles loading, schema verification, stratified splitting, and anti-leakage preprocessing.
"""

from dddcl.data.hf import (
    DatasetBundle,
    checked_config,
    load_dataset_from_hf,
    load_dataset_from_release,
    validate_csv_bytes,
)
from dddcl.data.splits import (
    DEFAULT_SPLIT_SPEC,
    SplitBundle,
    SplitSpec,
    compute_dataset_fingerprint,
    create_split,
    get_or_create_split,
    load_split,
    resolve_split_spec,
    save_split,
    split_cache_dir,
)
from dddcl.data.preprocess import (
    ProcessedSplit,
    get_scaler,
    prepare_processed_split,
)

__all__ = [
    "DatasetBundle",
    "checked_config",
    "load_dataset_from_hf",
    "load_dataset_from_release",
    "validate_csv_bytes",
    "DEFAULT_SPLIT_SPEC",
    "SplitBundle",
    "SplitSpec",
    "compute_dataset_fingerprint",
    "create_split",
    "get_or_create_split",
    "load_split",
    "resolve_split_spec",
    "save_split",
    "split_cache_dir",
    "ProcessedSplit",
    "get_scaler",
    "prepare_processed_split",
]

