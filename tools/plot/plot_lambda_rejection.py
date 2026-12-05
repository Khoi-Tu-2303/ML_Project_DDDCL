"""
Sáu biểu đồ hành vi lọc của ngưỡng lambda: tỷ lệ mẫu nhiễu bị loại (hàng trên) và tỷ lệ mẫu sạch
bị loại (hàng dưới) theo mức nhiễu NCAR, cho ba chiến lược (thứ tự ngẫu nhiên, SP-DDCL-Density,
SP-DDCL-Point). Tỷ lệ gộp các epoch chấm điểm; mỗi điểm là trung bình 30 seed, dải mờ là khoảng
tin cậy 95%. Đọc `outputs/lambda_filter/summary.csv`. Chạy từ gốc repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_lambda_rejection.py

Kết quả trong `outputs/lambda_filter/figures/`: `rejection_by_noise.png` và `.svg`.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_lambda_selectivity import OUTPUT_DIR, PANELS, RATES, SERIES, SUMMARY, plt, student_t  # noqa: E402

ROWS = [("noisy_rejected", "Tỷ lệ mẫu nhiễu bị loại"), ("clean_rejected", "Tỷ lệ mẫu sạch bị loại")]
ARMS = [panel for panel in PANELS if panel[0] != "oracle"]


def main():
    """Vẽ lưới 2 x 3 và ghi ra PNG, SVG."""
    summary = pd.read_csv(SUMMARY)
    summary = summary[summary.rate.isin(RATES)]
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(len(ROWS), len(ARMS), figsize=(13, 8), sharex=True, sharey=True)
    for row, (metric, ylabel) in enumerate(ROWS):
        for col, (arm, title) in enumerate(ARMS):
            ax = axes[row, col]
            for dataset, (color, marker) in SERIES.items():
                runs = summary[(summary.arm == arm) & (summary.dataset == dataset)].dropna(subset=[metric])
                stats = runs.groupby("rate")[metric].agg(["count", "mean", "std"])
                assert (stats["count"] == 30).all(), f"thiếu seed: {arm} {dataset}"
                half = student_t.ppf(0.975, stats["count"] - 1) * stats["std"] / stats["count"] ** 0.5
                x = 100 * stats.index.to_numpy()
                ax.fill_between(x, stats["mean"] - half, stats["mean"] + half, color=color, alpha=0.18, linewidth=0)
                ax.plot(x, stats["mean"], color=color, marker=marker, markersize=7, markeredgecolor="white",
                        markeredgewidth=0.8, linewidth=2, label=dataset)
            ax.set_xticks([100 * r for r in RATES])
            ax.set_xlim(-2, 32)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(axis="y", color="#e8e8e8")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=12)
                ax.text(-1.2, 0.98, "không có\nmẫu nhiễu", ha="left", va="top", fontsize=8.5, color="#777777")
            else:
                ax.set_xlabel("Mức nhiễu NCAR ρ (%)")
        axes[row, 0].set_ylabel(ylabel)
    fig.suptitle("Hành vi lọc của ngưỡng λ (0,4 → 0,6) theo mức nhiễu", fontsize=14, y=0.99)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=len(SERIES), frameon=False)
    fig.text(0.5, 0.01, "Trung bình 30 seed, dải mờ: khoảng tin cậy 95%. Tính ở các epoch chấm điểm, SMOTE tắt.",
             ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT_DIR / f"rejection_by_noise.{suffix}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
