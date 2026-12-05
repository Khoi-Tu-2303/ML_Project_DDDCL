"""
Vẽ tỷ lệ mẫu nhiễu bị curriculum DDCL xếp vào 1/3 khó nhất của thứ tự học.

Hàng trên: theo tỷ lệ nhiễu (gộp 5 dataset x 5 seed). Hàng dưới: theo dataset (gộp 4 mức nhiễu x 5 seed).
Đường đứt nét ở 33,3% là mức của việc xếp ngẫu nhiên.
Đầu vào là `outputs/label_noise/noise_difficulty.csv` (do `tools/analysis/noise_difficulty.py` ghi).
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_noise_difficulty.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path("outputs/label_noise/noise_difficulty.csv")
OUTPUT_DIR = Path("outputs/label_noise/figures")
NOISE_TITLES = {"ncar": "Nhiễu đều (NCAR)", "truncated": "Nhiễu ở mẫu xa tâm lớp", "boundary": "Nhiễu sát biên SVM"}
DATASETS = ["banknote", "cancer", "haberman", "liver", "pima"]
RANDOM_SHARE = 100 / 3
# chiến lược -> (tên hiển thị, màu, ký hiệu)
STYLES = {"ddcl_density": ("DDCL-Density", "#f47230", "s"), "ddcl_point": ("DDCL-Point", "#257de0", "^")}


def hard_share(table, keys):
    """
    Tỷ lệ (%) mẫu nhiễu nằm trong phần khó, gộp theo số mẫu.

    Tham số:
        table: bảng từng run đọc từ `noise_difficulty.csv`.
        keys: các cột dùng để nhóm.

    Trả về:
        Series chỉ mục theo `keys`.
    """
    totals = table.groupby(keys)[["noisy_in_hard", "n_noisy"]].sum()
    return 100 * totals.noisy_in_hard / totals.n_noisy


def tidy(ax):
    """Định dạng chung cho một ô và vẽ đường tham chiếu ngẫu nhiên."""
    ax.axhline(RANDOM_SHARE, color="#6b6b6b", linestyle="--", linewidth=1.6, label="Xếp ngẫu nhiên (33%)")
    ax.set_ylim(0, 90)
    ax.grid(axis="y", color="#ebebeb", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b0b0b0")
    ax.tick_params(colors="#404040", length=0, pad=6)


def main():
    """Vẽ hình 2 hàng x 3 cột và lưu dạng PNG và SVG."""
    table = pd.read_csv(INPUT)
    table["rate"] = (100 * table.noise_rate).round().astype(int)
    by_rate = hard_share(table, ["noise_type", "strategy", "rate"])
    by_dataset = hard_share(table, ["noise_type", "strategy", "dataset"])

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold"})
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.8), sharey=True)
    positions = np.arange(len(DATASETS))
    width = 0.38
    for col, (noise_type, title) in enumerate(NOISE_TITLES.items()):
        top, bottom = axes[0, col], axes[1, col]
        for index, (strategy, (label, color, marker)) in enumerate(STYLES.items()):
            series = by_rate.loc[noise_type, strategy]
            top.plot(series.index, series.values, color=color, marker=marker, linewidth=2.4, markersize=8,
                     markeredgecolor="white", markeredgewidth=1.2, label=label)
            values = by_dataset.loc[noise_type, strategy].loc[DATASETS].to_numpy()
            bars = bottom.bar(positions + (index - 0.5) * width, values, width=width - 0.04, color=color)
            bottom.bar_label(bars, fmt="%.0f", fontsize=9, color="#404040", padding=2)
        tidy(top)
        tidy(bottom)
        top.set_title(title, pad=10)
        top.set_xticks([5, 10, 20, 30])
        top.set_xlabel("Tỷ lệ nhiễu trong tập train (%)")
        bottom.set_xticks(positions, DATASETS, rotation=25, ha="right")
    axes[0, 0].set_ylabel("Mẫu nhiễu bị xếp khó (%)")
    axes[1, 0].set_ylabel("Mẫu nhiễu bị xếp khó (%)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
                  fontsize=12, handlelength=3)
    figure.text(0.5, 0.005, "\"Khó\" = 1/3 cuối của thứ tự học. Hàng trên: gộp 5 dataset × 5 seed. "
                "Hàng dưới: gộp 4 mức nhiễu × 5 seed.", ha="center", color="#555555", fontsize=10)
    figure.tight_layout(rect=(0, 0.025, 1, 0.945), h_pad=2.2, w_pad=1.8)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        figure.savefig(OUTPUT_DIR / f"noise_difficulty.{suffix}", dpi=250)
    plt.close(figure)


if __name__ == "__main__":
    main()
