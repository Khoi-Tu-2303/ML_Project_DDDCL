"""
Đếm số mẫu bị nhiễu nhãn mà curriculum DDCL xếp vào nhóm "khó".

Với mỗi (loại nhiễu, mức, dataset, seed), script dựng lại curriculum đúng như khi huấn luyện
(tâm lớp tính theo nhãn đã nhiễu, đặc trưng thô, SMOTE tắt, thứ tự `default`) rồi xem vị trí của
các mẫu bị lật trong thứ tự học. "Khó" = nằm trong 1/3 cuối của thứ tự; nếu nhiễu rải ngẫu nhiên
thì tỷ lệ này khoảng 33%. Không huấn luyện mô hình. Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/analysis/noise_difficulty.py

Kết quả: `outputs/label_noise/noise_difficulty.csv` (mỗi dòng một run).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dddcl.data.splits import get_or_create_split
from dddcl.runner import prepare_curriculum_for_run, get_dataset_bundle_smart, prepare_processed_split, resolve_split_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from noise_generate import NOISE_FUNCTIONS, RAW_CONFIG, SPLIT_CONFIG  # noqa: E402

DATASETS = ["haberman", "banknote", "cancer", "liver", "pima"]
STRATEGIES = ["ddcl_density", "ddcl_point"]
NOISE_RATES = [0.05, 0.10, 0.20, 0.30]
SEEDS = range(5)
HARD_FRACTION = 1 / 3
OUTPUT = Path("outputs/label_noise/noise_difficulty.csv")


def hardness_positions(data, y_noisy, strategy, seed):
    """
    Vị trí của từng mẫu train trong thứ tự học.

    Tham số:
        data: split đã tiền xử lý.
        y_noisy: nhãn train sau khi bơm nhiễu.
        strategy: `ddcl_density` hoặc `ddcl_point`.
        seed: seed của run.

    Trả về:
        Mảng theo thứ tự `data.train_ids`; 0 là mẫu được học đầu tiên (dễ nhất).
    """
    curriculum = prepare_curriculum_for_run(
        processed_train_X=data.X_train_scaled, raw_train_X=data.X_train_raw, train_y=y_noisy,
        train_ids=data.train_ids, dataset_id="", strategy=strategy, seed=seed,
        n_levels=6, kde_grid_points=200)[0]
    rank = {sample_id: i for i, sample_id in enumerate(curriculum.ordered_train_ids)}
    return np.array([rank[sample_id] for sample_id in data.train_ids])


def measure(positions, noisy):
    """
    So sánh vị trí của mẫu nhiễu với mẫu sạch.

    Tham số:
        positions: vị trí trong thứ tự học.
        noisy: mảng bool, True nếu nhãn bị lật.

    Trả về:
        dict gồm số mẫu nhiễu, số mẫu nhiễu nằm ở phần khó, tỷ lệ tương ứng của mẫu nhiễu và mẫu sạch,
        và AUC (xác suất một mẫu nhiễu bị xếp sau một mẫu sạch; 0.5 là ngẫu nhiên).
    """
    n, k = len(positions), int(noisy.sum())
    hard = positions >= n - round(n * HARD_FRACTION)
    ranks = rankdata(positions)
    auc = (ranks[noisy].sum() - k * (k + 1) / 2) / (k * (n - k)) if 0 < k < n else np.nan
    return {"n_train": n, "n_noisy": k, "noisy_in_hard": int(hard[noisy].sum()),
            "noisy_hard_share": hard[noisy].mean() if k else np.nan,
            "clean_hard_share": hard[~noisy].mean(), "auc": auc}


def main():
    """Chạy toàn bộ ma trận, ghi CSV và in bảng tổng hợp."""
    split_spec = resolve_split_spec(SPLIT_CONFIG)
    rows = []
    for dataset in DATASETS:
        bundle = get_dataset_bundle_smart(dataset, RAW_CONFIG)
        for seed in SEEDS:
            data = prepare_processed_split(bundle, get_or_create_split(bundle, seed, split_spec, Path("outputs/splits")))
            y = np.asarray(data.y_train)
            for noise_type, add_noise in NOISE_FUNCTIONS.items():
                for rate in NOISE_RATES:
                    y_noisy = add_noise(np.asarray(data.X_train_raw), y, rate, seed)[0]
                    for strategy in STRATEGIES:
                        positions = hardness_positions(data, y_noisy, strategy, seed)
                        rows.append({"dataset": dataset, "seed": seed, "noise_type": noise_type, "noise_rate": rate,
                                     "strategy": strategy, **measure(positions, y != y_noisy)})
    table = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)

    def summarize(keys):
        g = table.groupby(keys)
        total = g[["n_noisy", "noisy_in_hard"]].sum()
        total["noisy_hard_%"] = 100 * total.noisy_in_hard / total.n_noisy
        total["clean_hard_%"] = 100 * g.clean_hard_share.mean()
        total["auc"] = g.auc.mean()
        return total.round({"noisy_hard_%": 1, "clean_hard_%": 1, "auc": 3}).to_string()

    for keys in (["strategy", "noise_type"], ["strategy", "noise_type", "noise_rate"],
                 ["strategy", "noise_type", "dataset"]):
        print("\n" + summarize(keys))


if __name__ == "__main__":
    main()
