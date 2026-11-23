"""
Data splitting contract and SplitBundle definition.
Enforces train/validation/test splits by row ID without index leakage (default: stratified 70/20/10;
ratios and stratification come from the config's `split:` section, see `SplitSpec`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dddcl.data.hf import DatasetBundle
from dddcl.errors import ConfigError


@dataclass(frozen=True)
class SplitBundle:
    """
    Immutable container for row ID splits of a dataset.
    Preserves exact string IDs, ensuring all algorithms evaluate on identical test partitions.
    """
    dataset_id: str
    split_seed: int
    dataset_fingerprint: str
    train_ids: List[str]
    validation_ids: List[str]
    test_ids: List[str]
    class_counts: Dict[str, Dict[str, int]]

    @property
    def all_ids(self) -> List[str]:
        return self.train_ids + self.validation_ids + self.test_ids

    def validate_integrity(self, bundle: Optional[DatasetBundle] = None) -> None:
        """
        Verify:
        1. Disjoint partitions
        2. Union matches bundle row IDs
        3. Dataset fingerprint matches bundle
        """
        s_train = set(self.train_ids)
        s_val = set(self.validation_ids)
        s_test = set(self.test_ids)

        if len(s_train) != len(self.train_ids):
            raise ValueError("Duplicate IDs found in train_ids")
        if len(s_val) != len(self.validation_ids):
            raise ValueError("Duplicate IDs found in validation_ids")
        if len(s_test) != len(self.test_ids):
            raise ValueError("Duplicate IDs found in test_ids")

        if s_train & s_val:
            raise ValueError("train_ids and validation_ids intersect")
        if s_train & s_test:
            raise ValueError("train_ids and test_ids intersect")
        if s_val & s_test:
            raise ValueError("validation_ids and test_ids intersect")

        if bundle is not None:
            actual_fp = compute_dataset_fingerprint(bundle)
            if actual_fp != self.dataset_fingerprint:
                raise ValueError(
                    f"Dataset fingerprint mismatch: split expects {self.dataset_fingerprint}, bundle is {actual_fp}"
                )
            bundle_ids = set(bundle.row_ids)
            union_ids = s_train | s_val | s_test
            if union_ids != bundle_ids:
                raise ValueError("Union of split IDs does not match dataset row IDs")


def compute_dataset_fingerprint(bundle: DatasetBundle) -> str:
    """
    Compute a deterministic SHA-256 fingerprint from sorted (row_id, label) pairs and manifest hash.
    """
    hasher = hashlib.sha256()
    hasher.update(bundle.dataset_id.encode("utf-8"))
    hasher.update(bundle.manifest_hash.encode("utf-8"))
    for row_id, label in zip(bundle.row_ids, bundle.y):
        hasher.update(f"{row_id}:{label}".encode("utf-8"))
    return hasher.hexdigest()


@dataclass(frozen=True)
class SplitSpec:
    """Ratios and stratification of a split, i.e. the config's `split:` section."""
    train: float = 0.70
    validation: float = 0.20
    test: float = 0.10
    stratify: bool = True

    @property
    def tag(self) -> str:
        """Short name of the spec, e.g. `70-20-10_strat` or `80-10-10_random`."""
        pct = "-".join(f"{round(r * 100, 4):g}" for r in (self.train, self.validation, self.test))
        return f"{pct}_{'strat' if self.stratify else 'random'}"

    @property
    def is_default(self) -> bool:
        return self.tag == DEFAULT_SPLIT_SPEC.tag

    def as_record(self) -> Dict[str, Any]:
        return {"train": self.train, "validation": self.validation, "test": self.test, "stratify": self.stratify}


DEFAULT_SPLIT_SPEC = SplitSpec()
_SPLIT_KEYS = ("train", "validation", "test", "stratify")


def resolve_split_spec(split_cfg: Optional[Mapping[str, Any]]) -> SplitSpec:
    """Read the config's `split:` section (missing keys fall back to 0.7 / 0.2 / 0.1 / stratify true).

    Raises ConfigError on unknown keys, ratios outside (0, 1), ratios that do not sum to 1, or a non-boolean `stratify`.
    """
    if split_cfg is None:
        return DEFAULT_SPLIT_SPEC
    if not isinstance(split_cfg, Mapping):
        raise ConfigError(f"`split` must be a mapping with keys {list(_SPLIT_KEYS)}, got {split_cfg!r}.")
    unknown = sorted(set(split_cfg) - set(_SPLIT_KEYS))
    if unknown:
        raise ConfigError(f"Unknown key(s) in `split`: {unknown}. Valid: {list(_SPLIT_KEYS)}")

    values: Dict[str, Any] = {}
    for key in ("train", "validation", "test"):
        v = split_cfg.get(key, getattr(DEFAULT_SPLIT_SPEC, key))
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 < v < 1.0:
            raise ConfigError(f"`split.{key}` must be a number strictly between 0 and 1, got {v!r}.")
        values[key] = float(v)
    if abs(sum(values.values()) - 1.0) > 1e-6:
        raise ConfigError(
            f"`split` ratios must sum to 1.0, got train+validation+test = {sum(values.values()):.6g}."
        )
    stratify = split_cfg.get("stratify", True)
    if not isinstance(stratify, bool):
        raise ConfigError(f"`split.stratify` must be true or false, got {stratify!r}.")
    return SplitSpec(stratify=stratify, **values)


def split_cache_dir(splits_dir: Path, spec: SplitSpec = DEFAULT_SPLIT_SPEC) -> Path:
    """Directory holding the `<dataset>/seed_<n>.json` files of `spec`.

    The default spec (70/20/10, stratified) keeps the historical layout, i.e. `splits_dir` itself, so the existing
    split files stay valid. Any other spec lives in its own sub-directory `splits_dir/<spec.tag>`.
    """
    splits_dir = Path(splits_dir)
    return splits_dir if spec.is_default else splits_dir / spec.tag


def get_or_create_split(
    bundle: DatasetBundle,
    seed: int,
    spec: SplitSpec = DEFAULT_SPLIT_SPEC,
    splits_dir: Path = Path("outputs/splits"),
) -> SplitBundle:
    """Return the cached split of (dataset, seed, spec), drawing and caching it first when it does not exist yet."""
    root = split_cache_dir(splits_dir, spec)
    path = root / bundle.dataset_id / f"seed_{seed}.json"
    if path.is_file():
        return load_split(path, bundle=bundle)
    split = create_split(
        bundle, seed, spec.train, spec.validation, spec.test, stratify=spec.stratify
    )
    save_split(split, out_dir=root)
    return split


def create_split(
    bundle: DatasetBundle,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    stratify: bool = True,
) -> SplitBundle:
    """
    Create a train/validation/test split on row IDs using scikit-learn (default 70/20/10, stratified by label).
    First separates test (e.g. 10%), then validation (e.g. 20/90 ~ 22.22% of the remaining 90%).
    With `stratify=False` the same two steps draw plain random splits.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    df = bundle.frame[[bundle.row_id_column, bundle.label_column]].copy()
    y = df[bundle.label_column].values
    ids = df[bundle.row_id_column].values

    # Step 1: test split
    rem_ids, test_ids, rem_y, test_y = train_test_split(
        ids,
        y,
        test_size=test_ratio,
        stratify=y if stratify else None,
        random_state=seed,
    )

    # Step 2: validation from the remainder
    val_fraction_of_rem = val_ratio / (train_ratio + val_ratio)
    train_ids, val_ids, train_y, val_y = train_test_split(
        rem_ids,
        rem_y,
        test_size=val_fraction_of_rem,
        stratify=rem_y if stratify else None,
        random_state=seed,
    )

    # Count breakdown
    def counts(arr_y: np.ndarray) -> Dict[str, int]:
        unique, counts = np.unique(arr_y, return_counts=True)
        return {str(k): int(v) for k, v in zip(unique, counts)}

    class_breakdown = {
        "train": counts(train_y),
        "validation": counts(val_y),
        "test": counts(test_y),
        "total": counts(y),
    }

    split = SplitBundle(
        dataset_id=bundle.dataset_id,
        split_seed=seed,
        dataset_fingerprint=compute_dataset_fingerprint(bundle),
        train_ids=train_ids.tolist(),
        validation_ids=val_ids.tolist(),
        test_ids=test_ids.tolist(),
        class_counts=class_breakdown,
    )
    split.validate_integrity(bundle)
    return split


def save_split(split: SplitBundle, out_dir: Path = Path("outputs/splits")) -> Path:
    """
    Save split configuration to disk in JSON format.
    Location: out_dir / dataset_id / seed_{split_seed}.json
    """
    target_dir = out_dir / split.dataset_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / f"seed_{split.split_seed}.json"

    data = asdict(split)
    target_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return target_file


def load_split(split_file: Path, bundle: Optional[DatasetBundle] = None) -> SplitBundle:
    """
    Load a split configuration from JSON and validate its integrity against the dataset bundle.
    """
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    data = json.loads(split_file.read_text(encoding="utf-8"))
    split = SplitBundle(
        dataset_id=data["dataset_id"],
        split_seed=int(data["split_seed"]),
        dataset_fingerprint=data["dataset_fingerprint"],
        train_ids=list(data["train_ids"]),
        validation_ids=list(data["validation_ids"]),
        test_ids=list(data["test_ids"]),
        class_counts=data["class_counts"],
    )
    split.validate_integrity(bundle)
    return split



def redraw_stratified_validation(
    base: SplitBundle, bundle: DatasetBundle, member_seed: int, stratify: bool = True
) -> SplitBundle:
    """Same test set as `base`, but train/validation redrawn (stratified unless `stratify=False`) from the non-test rows with `member_seed`.

    Used for ensemble members that must not share a validation split. The test ids are untouched, so all
    members are still evaluated on the same rows. `split_seed` stays that of `base` (it names the file).
    """
    test = set(base.test_ids)
    rest = [rid for rid in bundle.row_ids if rid not in test]  # file order: deterministic whatever base.train_ids order is
    labels = dict(zip(bundle.row_ids, bundle.y.tolist()))
    y = np.array([labels[r] for r in rest])
    val_fraction = len(base.validation_ids) / (len(base.train_ids) + len(base.validation_ids))
    train_ids, val_ids = train_test_split(
        np.array(rest), test_size=val_fraction, stratify=y if stratify else None, random_state=member_seed
    )

    def counts(ids) -> Dict[str, int]:
        values, n = np.unique([labels[i] for i in ids], return_counts=True)
        return {str(k): int(v) for k, v in zip(values, n)}

    split = SplitBundle(
        dataset_id=base.dataset_id, split_seed=base.split_seed,
        dataset_fingerprint=base.dataset_fingerprint, train_ids=train_ids.tolist(), validation_ids=val_ids.tolist(),
        test_ids=list(base.test_ids),
        class_counts={"train": counts(train_ids), "validation": counts(val_ids), "test": counts(base.test_ids),
                      "total": counts(bundle.row_ids)},
    )
    split.validate_integrity(bundle)
    return split
