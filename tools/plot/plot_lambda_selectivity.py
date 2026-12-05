"""
Biểu đồ độ chọn lọc của ngưỡng lambda theo mức nhiễu NCAR.

Độ chọn lọc của một run = tỷ lệ mẫu nhiễu bị loại trừ tỷ lệ mẫu sạch bị loại, gộp các epoch chấm điểm.
Hàng trên vẽ độ chọn lọc (không xác định ở mức 0% vì không có mẫu nhiễu), hàng dưới vẽ tỷ lệ mẫu sạch bị loại.
Mỗi điểm là trung bình qua các seed, dải mờ là khoảng tin cậy 95% (phân phối t).
Đọc `outputs/lambda_filter/summary.csv` do `tools/experiment/lambda_filter_run.py` sinh. Chạy từ gốc repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_lambda_selectivity.py

Kết quả trong `outputs/lambda_filter/figures/`: `selectivity_by_noise.png`, `.svg` và `.csv` (số của biểu đồ).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

SUMMARY = Path("outputs/lambda_filter/summary.csv")
OUTPUT_DIR = Path("outputs/lambda_filter/figures")
RATES = [0.0, 0.10, 0.20, 0.30]
METRICS = [("selectivity", "Độ chọn lọc\n(tỷ lệ nhiễu bị loại − tỷ lệ sạch bị loại)"),
           ("clean_rejected", "Tỷ lệ mẫu sạch bị loại")]
PANELS = [("self_paced", "Thứ tự ngẫu nhiên"), ("sp_ddcl_density", "SP-DDCL-Density"),
          ("sp_ddcl_point", "SP-DDCL-Point"), ("oracle", "Oracle (gom nhiễu xuống cuối)")]
# dataset -> (màu, ký hiệu)
SERIES = {"banknote": ("#257de0", "o"), "cancer": ("#f47230", "s"), "haberman": ("#00b894", "^"),
          "pima": ("#f2a600", "D"), "liver": ("#ee7fac", "v")}


def metric_table(summary):
    """
    Trung bình và nửa độ rộng khoảng tin cậy 95% của độ chọn lọc và tỷ lệ mẫu sạch bị loại.

    Tham số:
        summary: bảng mỗi dòng một run (`summary.csv`).

    Trả về:
        DataFrame gồm `metric`, `arm`, `dataset`, `rate`, `n`, `mean`, `ci95_half`. Ô không xác định bị bỏ.
    """
    runs = summary[summary.rate.isin(RATES)].copy()
    runs["selectivity"] = runs.noisy_rejected - runs.clean_rejected
    long = runs.melt(id_vars=["arm", "dataset", "rate", "seed"], value_vars=[m for m, _ in METRICS],
                     var_name="metric").dropna(subset=["value"])
    table = long.groupby(["metric", "arm", "dataset", "rate"]).value.agg(n="count", mean="mean", sd="std").reset_index()
    table["ci95_half"] = student_t.ppf(0.975, table.n - 1) * table.sd / np.sqrt(table.n)
    return table.drop(columns="sd")


def plot(table):
    """Vẽ lưới 2 x 4: hàng là chỉ số, cột là nhánh, mỗi đường một bộ dữ liệu."""
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(len(METRICS), len(PANELS), figsize=(16, 8), sharex=True, sharey="row")
    for row, (metric, ylabel) in enumerate(METRICS):
        for col, (arm, title) in enumerate(PANELS):
            ax = axes[row, col]
            for dataset, (color, marker) in SERIES.items():
                part = table[(table.metric == metric) & (table.arm == arm) & (table.dataset == dataset)]
                part = part.sort_values("rate")
                if part.empty:
                    continue
                x = 100 * part.rate.to_numpy()
                ax.fill_between(x, part["mean"] - part.ci95_half, part["mean"] + part.ci95_half,
                                color=color, alpha=0.18, linewidth=0)
                ax.plot(x, part["mean"], color=color, marker=marker, markersize=7, markeredgecolor="white",
                        markeredgewidth=0.8, linewidth=2, label=dataset)
            ax.axhline(0, color="#808080", linewidth=1, linestyle="--")
            ax.set_xticks([100 * r for r in RATES])
            ax.grid(axis="y", color="#e8e8e8")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=12)
                ax.text(0, 0.98, "không xác định\nở 0%", ha="center", va="top", fontsize=8.5, color="#777777")
            else:
                ax.set_xlabel("Mức nhiễu NCAR ρ (%)")
            if arm == "oracle":
                ax.set_facecolor("#f6f6f6")
        axes[row, 0].set_ylabel(ylabel)
        axes[row, 0].set_ylim(-0.05, 1.05)
    # oracle không có run ở 0% (trùng SP-DDCL-Point khi không có nhiễu)
    axes[1, 0].set_xlim(-3, 33)
    fig.suptitle("Hành vi lọc của ngưỡng λ (0,4 → 0,6) theo mức nhiễu", fontsize=14, y=0.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=len(SERIES), frameon=False)
    fig.text(0.5, 0.01, "Trung bình 30 seed, dải mờ: khoảng tin cậy 95%. Tính ở các epoch chấm điểm, SMOTE tắt. "
             "Oracle cần biết trước nhãn bị lật; ở 0% nó trùng SP-DDCL-Point nên không chạy riêng.",
             ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT_DIR / f"selectivity_by_noise.{suffix}", dpi=200)
    plt.close(fig)


def main():
    table = metric_table(pd.read_csv(SUMMARY))
    assert (table.n == 30).all(), f"thiếu seed:\n{table[table.n != 30]}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "selectivity_by_noise.csv", index=False)
    plot(table)
    for metric, _ in METRICS:
        print(f"\n{metric}")
        print(table[table.metric == metric].pivot(index=["arm", "dataset"], columns="rate", values="mean")
              .round(2).to_string())
    print("\nNửa khoảng tin cậy lớn nhất:", round(table.ci95_half.max(), 3))


if __name__ == "__main__":
    main()
