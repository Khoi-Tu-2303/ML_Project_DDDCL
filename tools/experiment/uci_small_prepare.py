"""Tải 8 dataset nhỏ và dựng một release cục bộ (cùng schema với hf_release) cho runner.

Nguồn: UCI Machine Learning Repository; riêng `appendicitis` không có trên UCI nên lấy từ KEEL.
Chỉ tải về và ghi vào outputs/uci_small/, không công bố đi đâu.

Usage (chạy từ gốc repo):
  python tools/experiment/uci_small_prepare.py
"""

import hashlib
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dddcl.data.hf import load_dataset_from_release
from dddcl.data.splits import SplitBundle, compute_dataset_fingerprint, get_or_create_split, save_split

ROOT = Path("outputs/uci_small")
RAW, RELEASE, SPLITS = ROOT / "raw", ROOT / "release", ROOT / "splits"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
SEEDS = range(1)  # khớp `seeds` trong configs/uci_small_*.yaml

# id -> (url, số mẫu, số đặc trưng, số lớp) đúng theo bảng yêu cầu
SOURCES = {
    "hepatitis": (UCI + "hepatitis/hepatitis.data", 80, 19, 2),
    "appendicitis": ("https://sci2s.ugr.es/keel/dataset/data/classification/appendicitis.zip", 106, 7, 2),
    "glass": (UCI + "glass/glass.data", 214, 9, 6),
    "sonar": (UCI + "undocumented/connectionist-bench/sonar/sonar.all-data", 208, 60, 2),
    "bupa": (UCI + "liver-disorders/bupa.data", 345, 6, 2),
    "ecoli": (UCI + "ecoli/ecoli.data", 336, 7, 8),
    "ionosphere": (UCI + "ionosphere/ionosphere.data", 351, 33, 2),
    "haberman": (UCI + "haberman/haberman.data", 306, 3, 2),
}


def fetch(url: str) -> bytes:
    """Return the bytes of `url`, cached under outputs/uci_small/raw/."""
    path = RAW / url.rsplit("/", 1)[-1]
    if not path.is_file():
        RAW.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def parse(name: str, blob: bytes) -> tuple[pd.DataFrame, pd.Series]:
    """Parse one source file into (features, raw labels)."""
    if name == "appendicitis":
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            text = archive.read("appendicitis.dat").decode()
        frame = pd.read_csv(io.StringIO(text.split("@data")[1].strip()), header=None)
    elif name == "ecoli":
        frame = pd.read_csv(io.BytesIO(blob), header=None, sep=r"\s+").iloc[:, 1:]  # bỏ tên chuỗi
    else:
        frame = pd.read_csv(io.BytesIO(blob), header=None, na_values="?")
    if name == "hepatitis":
        frame = frame.dropna()  # 155 -> 80 mẫu đầy đủ
        return frame.iloc[:, 1:], frame.iloc[:, 0]  # lớp ở cột đầu
    if name == "glass":
        frame = frame.iloc[:, 1:]  # bỏ cột Id
    features, labels = frame.iloc[:, :-1], frame.iloc[:, -1]
    if name == "ionosphere":
        features = features.loc[:, features.nunique() > 1]  # cột hằng 0: 34 -> 33 đặc trưng
    return features, labels


def rare_to_train_split(bundle, seed: int) -> SplitBundle:
    """70/20/10 split for a dataset with classes too small to stratify twice (ecoli: two classes of 2 samples).

    All rows of the classes with fewer than 5 samples go to train; the other classes are split stratified so that
    the overall sizes stay about 70/20/10. Returns the SplitBundle of (bundle, seed).
    """
    ids = np.array(bundle.row_ids)
    y = bundle.y.to_numpy()
    counts = Counter(y.tolist())
    rare = np.array([counts[v] < 5 for v in y])
    n_test = int(np.ceil(0.1 * len(y)))
    n_val = int(np.ceil(0.2 / 0.9 * (len(y) - n_test)))
    rest, test, rest_y, _ = train_test_split(ids[~rare], y[~rare], test_size=n_test, stratify=y[~rare], random_state=seed)
    train, val = train_test_split(rest, test_size=n_val, stratify=rest_y, random_state=seed)
    train = np.concatenate([train, ids[rare]])
    train = train[np.random.RandomState(seed).permutation(len(train))]
    label = dict(zip(bundle.row_ids, y.tolist()))
    tally = lambda rows: {str(k): v for k, v in sorted(Counter(label[r] for r in rows).items())}
    split = SplitBundle(
        dataset_id=bundle.dataset_id, split_seed=seed, dataset_fingerprint=compute_dataset_fingerprint(bundle),
        train_ids=train.tolist(), validation_ids=val.tolist(), test_ids=test.tolist(),
        class_counts={"train": tally(train), "validation": tally(val), "test": tally(test), "total": tally(ids)},
    )
    split.validate_integrity(bundle)
    return split


def main() -> None:
    """Build the release folder and all splits; fail if a dataset does not match the requested shape."""
    (RELEASE / "data").mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "datasets": {}}
    for name, (url, n_rows, n_features, n_classes) in SOURCES.items():
        blob = fetch(url)
        features, labels = parse(name, blob)
        codes, uniques = pd.factorize(labels, sort=True)
        assert features.shape == (n_rows, n_features) and len(uniques) == n_classes, (name, features.shape, len(uniques))
        columns = [f"f{i}" for i in range(n_features)]
        table = features.astype(float)
        table.columns = columns
        table.insert(0, "row_id", [f"{name}_{i:04d}" for i in range(n_rows)])
        table["label"] = codes
        csv_blob = table.to_csv(index=False, lineterminator="\n").encode()
        (RELEASE / "data" / f"{name}.csv").write_bytes(csv_blob)
        manifest["datasets"][name] = {
            "filename": f"data/{name}.csv", "sha256": hashlib.sha256(csv_blob).hexdigest(),
            "n_rows": n_rows, "row_id_column": "row_id", "label_column": "label", "feature_columns": columns,
            "class_counts": {str(k): int(v) for k, v in sorted(Counter(codes.tolist()).items())},
            "label_meanings": {str(i): str(u) for i, u in enumerate(uniques)},
            "source_url": url, "source_sha256": hashlib.sha256(blob).hexdigest(),
        }
    (RELEASE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for name, entry in manifest["datasets"].items():
        bundle = load_dataset_from_release(RELEASE, name)
        fallback = 0
        for seed in SEEDS:
            if name == "ecoli":  # hai lớp chỉ có 2 mẫu: phân tầng chuẩn không làm được
                path = SPLITS / name / f"seed_{seed}.json"
                if not path.is_file():
                    save_split(rare_to_train_split(bundle, seed), out_dir=SPLITS)
                fallback += 1
            get_or_create_split(bundle, seed, splits_dir=SPLITS)
        split = get_or_create_split(bundle, 0, splits_dir=SPLITS)
        print(f"{name:13s} n={entry['n_rows']:4d} d={len(entry['feature_columns']):2d} classes={entry['class_counts']} "
              f"split={len(split.train_ids)}/{len(split.validation_ids)}/{len(split.test_ids)} custom={fallback}")


if __name__ == "__main__":
    main()
