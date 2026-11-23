"""The authors' own ensemble files (Table 3 protocol), read as a DatasetBundle.

For each dataset the authors ship two CSV files: `ensemble/<Name>.csv` (train) and `ensemble/<Name>_test.csv` (a fixed
test file). The test file was drawn independently of the train file, so most test rows also appear in the train file
(docs/21_ENSEMBLE_GAP.md, G1/G2). Reading them as-is reproduces what the authors' code sees.

Row ids are `tr:<n>` (train file, in file order) and `te:<n>` (test file); equal values in the two files keep separate ids.
The files are NOT part of this repository: `data_dir` must point to the authors' `RealData` folder.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import ConfigError
from .hf import DatasetBundle
from .splits import SplitBundle, compute_dataset_fingerprint

AUTHOR_FILE_STEMS = {
    "haberman": "Haberman",
    "liver": "Liver_Disorder",
    "pima": "Pima_Indians_Diabetes",
    "new_thyroid": "New-Thyroid",
}
DEFAULT_AUTHOR_DATA_DIR = "../DDCL/RealData"
AUTHOR_REVISION = "author_ensemble_files"
VAL_FRACTION = 0.2 

@lru_cache(maxsize=None)
def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def author_file_paths(dataset_id: str, data_dir: str | Path | None) -> tuple[Path, Path]:
    """(train file, test file) of `dataset_id`; ConfigError if the dataset has no author file or it is missing."""
    if dataset_id not in AUTHOR_FILE_STEMS:
        raise ConfigError(
            f"Dataset '{dataset_id}' has no author ensemble file. Available: {sorted(AUTHOR_FILE_STEMS)}"
        )
    base = Path(data_dir or DEFAULT_AUTHOR_DATA_DIR) / "ensemble"
    stem = AUTHOR_FILE_STEMS[dataset_id]
    train, test = base / f"{stem}.csv", base / f"{stem}_test.csv"
    for path in (train, test):
        if not path.is_file():
            raise ConfigError(
                f"Author dataset file not found: {path}. Set `author_data_dir` to the authors' RealData folder."
            )
    return train, test


def load_author_bundle(dataset_id: str, data_dir: str | Path | None = None) -> DatasetBundle:
    """DatasetBundle with the train file followed by the test file (ids `tr:*` then `te:*`)."""
    train_path, test_path = author_file_paths(dataset_id, data_dir)
    train_file, test_file = _read(str(train_path)), _read(str(test_path))
    features = [c for c in train_file.columns if c != "class"]
    train = train_file.assign(row_id=[f"tr:{i:05d}" for i in range(len(train_file))])
    test = test_file[train_file.columns].assign(row_id=[f"te:{i:05d}" for i in range(len(test_file))])
    frame = pd.concat([train, test], ignore_index=True).rename(columns={"class": "label"})
    frame = frame[["row_id", *features, "label"]]
    frame["label"] = frame["label"].astype(int)
    return DatasetBundle(
        dataset_id=dataset_id, frame=frame, feature_columns=features, label_column="label",
        row_id_column="row_id", label_meanings={},
        data_revision=AUTHOR_REVISION, manifest_hash=AUTHOR_REVISION, n_classes=int(frame["label"].nunique()),
    )


def n_train_file_rows(bundle: DatasetBundle) -> int:
    return sum(1 for rid in bundle.row_ids if str(rid).startswith("tr:"))


def make_author_split(bundle: DatasetBundle, seed: int) -> SplitBundle:
    """Train/val/test as the authors' code does: test = the test file, val = 20% random rows of the train file."""
    ids = bundle.frame["row_id"].tolist()
    n_train = n_train_file_rows(bundle)
    tr_ids, te_ids = ids[:n_train], ids[n_train:]
    perm = np.random.RandomState(seed).permutation(len(tr_ids))
    n_val = int(round(VAL_FRACTION * len(tr_ids)))
    val_ids = [tr_ids[i] for i in perm[:n_val]]
    train_ids = [tr_ids[i] for i in sorted(perm[n_val:])] 
    labels = dict(zip(bundle.frame["row_id"], bundle.frame["label"]))

    def counts(subset):
        return {str(k): int(v) for k, v in Counter(labels[i] for i in subset).items()}

    return SplitBundle(
        dataset_id=bundle.dataset_id, split_seed=seed,
        dataset_fingerprint=compute_dataset_fingerprint(bundle), train_ids=train_ids, validation_ids=val_ids,
        test_ids=te_ids,
        class_counts={"train": counts(train_ids), "validation": counts(val_ids), "test": counts(te_ids), "total": counts(ids)},
    )
