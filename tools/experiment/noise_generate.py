"""
Sinh nhiễu nhãn trên tập train của từng (dataset, seed) bằng ba hàm trong `tools/data/add_noise.py`.

Validation và test giữ nhãn sạch. Script không huấn luyện mô hình.
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/experiment/noise_generate.py

Kết quả trong `outputs/noise/`:
    flips.csv    mỗi dòng là một nhãn train bị lật
    runs.csv     mỗi dòng là một (dataset, seed, loại nhiễu, mức nhiễu) kèm tỷ lệ thực tế
    summary.csv  trung bình qua các seed
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dddcl.data.splits import get_or_create_split
from dddcl.runner import get_dataset_bundle_smart, prepare_processed_split, resolve_split_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from add_noise import add_ncar_noise, add_nnar_decision_boundary, add_nnar_geometric_truncated  # noqa: E402

DATASETS = ["haberman", "banknote", "cancer", "liver", "pima"]
NOISE_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]
SEEDS = range(5)
TAIL_FRACTION = 0.5
SHARPNESS = 2.0
OUTPUT_DIR = Path("outputs/noise")
RAW_CONFIG = {"data_config": "configs/data_hf.json"}
SPLIT_CONFIG = {"train": 0.7, "validation": 0.2, "test": 0.1, "stratify": True}

NOISE_FUNCTIONS = {
    "ncar": lambda X, y, rate, seed: add_ncar_noise(y, rate, random_state=seed),
    "truncated": lambda X, y, rate, seed: add_nnar_geometric_truncated(
        X, y, noise_rate=rate, tail_fraction=TAIL_FRACTION, random_state=seed),
    "boundary": lambda X, y, rate, seed: add_nnar_decision_boundary(
        X, y, noise_rate=rate, sharpness=SHARPNESS, random_state=seed),
}


def describe_noise(y_clean, y_noisy):
    """
    Tóm tắt một lần bơm nhiễu.

    Tham số:
        y_clean: nhãn gốc.
        y_noisy: nhãn sau khi bơm nhiễu.

    Trả về:
        dict gồm tỷ lệ nhiễu thực tế, tỷ lệ bị lật của lớp thiểu số và lớp đa số
        (xác định theo nhãn gốc), và tỷ lệ nhãn sai trong nhóm mang nhãn thiểu số sau nhiễu.
    """
    classes, counts = np.unique(y_clean, return_counts=True)
    minority, majority = classes[counts.argmin()], classes[counts.argmax()]
    flipped = y_clean != y_noisy
    labelled_minority = y_noisy == minority
    return {
        "actual_rate": flipped.mean(),
        "minority_flip_rate": flipped[y_clean == minority].mean(),
        "majority_flip_rate": flipped[y_clean == majority].mean(),
        "wrong_share_in_noisy_minority": flipped[labelled_minority].mean() if labelled_minority.any() else np.nan,
    }


def main():
    """Chạy toàn bộ ma trận dataset x seed x loại nhiễu x mức nhiễu và ghi ba file CSV."""
    split_spec = resolve_split_spec(SPLIT_CONFIG)
    runs, flips = [], []
    for dataset in DATASETS:
        bundle = get_dataset_bundle_smart(dataset, RAW_CONFIG)
        for seed in SEEDS:
            split = get_or_create_split(bundle, seed, split_spec, Path("outputs/splits"))
            data = prepare_processed_split(bundle, split)
            X, y = np.asarray(data.X_train_raw), np.asarray(data.y_train)
            for noise_type, add_noise in NOISE_FUNCTIONS.items():
                for rate in NOISE_RATES:
                    y_noisy, indices = add_noise(X, y, rate, seed)
                    key = {"dataset": dataset, "seed": seed, "noise_type": noise_type, "noise_rate": rate}
                    runs.append({**key, "n_train": len(y), "n_flipped": len(indices), **describe_noise(y, y_noisy)})
                    flips.extend(
                        {**key, "row_id": data.train_ids[i], "y_clean": y[i], "y_noisy": y_noisy[i]}
                        for i in indices)
        print(dataset, "done", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(runs)
    keys = ["dataset", "noise_type", "noise_rate"]
    summary = runs.drop(columns="seed").groupby(keys, sort=False).mean().reset_index()
    summary["actual_rate_sd"] = runs.groupby(keys, sort=False)["actual_rate"].std().to_numpy()
    runs.to_csv(OUTPUT_DIR / "runs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    pd.DataFrame(flips).to_csv(OUTPUT_DIR / "flips.csv", index=False)

    table = summary.pivot_table(index=["dataset", "noise_type"], columns="noise_rate", values="actual_rate")
    print("\nTỷ lệ nhiễu thực tế (trung bình các seed)")
    print((100 * table).round(1).to_string())
    top = summary[summary.noise_rate == max(NOISE_RATES)].set_index(["dataset", "noise_type"])
    print(f"\nTại mức {max(NOISE_RATES):.0%}")
    print((100 * top[["minority_flip_rate", "majority_flip_rate", "wrong_share_in_noisy_minority",
                      "actual_rate_sd"]]).round(1).to_string())


if __name__ == "__main__":
    main()
