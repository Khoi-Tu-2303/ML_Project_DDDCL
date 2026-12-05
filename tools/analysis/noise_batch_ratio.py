"""
Tỷ lệ nhiễu nhãn trong từng batch của một epoch, theo thứ tự độ khó.

Với mỗi (loại nhiễu, mức, dataset, seed, chiến lược), script dựng lại curriculum đúng như khi huấn luyện
(như `noise_difficulty.py`), cắt thứ tự học thành batch 32 và đếm số nhãn bị lật trong mỗi batch.
Thứ tự batch không đổi giữa các epoch nên một epoch đại diện cho cả quá trình. `no_curriculum`
(hoán vị ngẫu nhiên theo seed) là mốc đối chiếu. Không huấn luyện mô hình. Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/analysis/noise_batch_ratio.py

Kết quả trong `outputs/label_noise/`:
    batch_noise_ratio.csv           mỗi dòng một batch của một run
    figures/batch_noise_ratio.png   tỷ lệ nhiễu theo batch tại mức 20%
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dddcl.data.splits import get_or_create_split  # noqa: E402
from dddcl.runner import get_dataset_bundle_smart, prepare_processed_split, resolve_split_spec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_difficulty import DATASETS, NOISE_RATES, SEEDS, hardness_positions  # noqa: E402
from noise_generate import NOISE_FUNCTIONS, RAW_CONFIG, SPLIT_CONFIG  # noqa: E402

STRATEGIES = ["no_curriculum", "ddcl_density", "ddcl_point"]
BATCH_SIZE = 32
PLOT_RATE = 0.20
OUTPUT = Path("outputs/label_noise/batch_noise_ratio.csv")
FIGURE = Path("outputs/label_noise/figures/batch_noise_ratio.png")
NOISE_TITLES = {"ncar": "Nhiễu đều (NCAR)", "truncated": "Nhiễu ở mẫu xa tâm lớp", "boundary": "Nhiễu sát biên SVM"}
# chiến lược -> (tên hiển thị, màu, ký hiệu)
STYLES = {"no_curriculum": ("No Curriculum", "#8a8a8a", "o"),
          "ddcl_density": ("DDCL-Density", "#f47230", "s"),
          "ddcl_point": ("DDCL-Point", "#257de0", "^")}


def batch_counts(positions, noisy):
    """
    Đếm mẫu nhiễu trong từng batch.

    Tham số:
        positions: vị trí của từng mẫu trong thứ tự học (0 = học đầu tiên).
        noisy: mảng bool cùng thứ tự, True nếu nhãn bị lật.

    Trả về:
        DataFrame gồm `batch` (từ 1), `n_batches`, `batch_size`, `n_noisy`.
    """
    batch = positions // BATCH_SIZE
    size = np.bincount(batch)
    n_noisy = np.bincount(batch, weights=noisy.astype(float), minlength=len(size)).astype(int)
    return pd.DataFrame({"batch": np.arange(1, len(size) + 1), "n_batches": len(size),
                         "batch_size": size, "n_noisy": n_noisy})


def collect():
    """Chạy toàn bộ ma trận và trả về bảng mỗi dòng một batch của một run."""
    split_spec = resolve_split_spec(SPLIT_CONFIG)
    frames = []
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
                        frames.append(batch_counts(positions, y != y_noisy).assign(
                            dataset=dataset, seed=seed, noise_type=noise_type, noise_rate=rate, strategy=strategy))
        print(dataset, "done", flush=True)
    return pd.concat(frames, ignore_index=True)


def noise_share(table, keys):
    """
    Tỷ lệ nhiễu (%) gộp theo số mẫu.

    Tham số:
        table: bảng batch.
        keys: các cột dùng để nhóm.

    Trả về:
        Series chỉ mục theo `keys`.
    """
    totals = table.groupby(keys, observed=True)[["n_noisy", "batch_size"]].sum()
    return 100 * totals.n_noisy / totals.batch_size


def plot(table):
    """Vẽ tỷ lệ nhiễu theo số thứ tự batch tại mức `PLOT_RATE`: hàng là loại nhiễu, cột là dataset."""
    share = noise_share(table[table.noise_rate == PLOT_RATE], ["noise_type", "dataset", "strategy", "batch"])
    fig, axes = plt.subplots(len(NOISE_TITLES), len(DATASETS), figsize=(18, 9), sharey=True, squeeze=False)
    for row, (noise_type, title) in enumerate(NOISE_TITLES.items()):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            for strategy, (label, color, marker) in STYLES.items():
                values = share.loc[noise_type, dataset, strategy]
                ax.plot(values.index, values.to_numpy(), color=color, marker=marker, markersize=4, label=label)
            ax.axhline(100 * PLOT_RATE, color="#404040", linestyle="--", linewidth=1, label="Mức nhiễu đặt")
            ax.grid(axis="y", color="#ebebeb")
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(dataset)
            if col == 0:
                ax.set_ylabel(f"{title}\nTỷ lệ nhiễu trong batch (%)")
            if row == len(NOISE_TITLES) - 1:
                ax.set_xlabel("Batch (dễ → khó)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main():
    """Ghi CSV, vẽ hình và in các bảng tổng hợp."""
    table = collect()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    plot(table)

    # Các dataset có số batch khác nhau nên khi gộp dùng vị trí tương đối (tâm batch tính theo số mẫu)
    end = table.groupby(["dataset", "seed", "noise_type", "noise_rate", "strategy"]).batch_size.cumsum()
    total = table.groupby(["dataset", "seed", "noise_type", "noise_rate", "strategy"]).batch_size.transform("sum")
    table["fifth"] = pd.cut((end - table.batch_size / 2) / total, np.linspace(0, 1, 6),
                            labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])

    pd.set_option("display.width", 200)
    print("\nTỷ lệ nhiễu (%) theo vị trí batch trong epoch, gộp 5 dataset x 5 seed")
    print(noise_share(table, ["noise_type", "noise_rate", "strategy", "fifth"]).unstack("fifth").round(1).to_string())
    top = table[table.noise_rate == PLOT_RATE]
    for strategy in STRATEGIES:
        print(f"\n{strategy}, mức {PLOT_RATE:.0%}: tỷ lệ nhiễu (%) theo số thứ tự batch")
        wide = noise_share(top[top.strategy == strategy], ["dataset", "noise_type", "batch"]).unstack("batch")
        print(wide.round(0).to_string(na_rep=""))
    print("\nSố mẫu của từng batch (seed 0)")
    one = top[(top.seed == 0) & (top.noise_type == "ncar") & (top.strategy == "ddcl_point")]
    print(one.pivot(index="dataset", columns="batch", values="batch_size").to_string(na_rep=""))


if __name__ == "__main__":
    main()
