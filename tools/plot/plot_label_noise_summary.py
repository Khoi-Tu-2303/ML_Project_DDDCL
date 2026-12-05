"""
Hình tổng hợp thực nghiệm nhiễu nhãn, bố cục để đưa lên poster.

Hàng trên: chỉ số test trung bình của 3 chiến lược theo tỷ lệ nhiễu.
Hàng dưới: chênh lệch DDCL trừ no_curriculum, ghép cặp theo (dataset, seed), kèm khoảng tin cậy 95%.
Khoảng tin cậy coi 25 cặp (5 dataset x 5 seed) là độc lập, nên chỉ mang tính tham khảo.
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_label_noise_summary.py               # accuracy
    .\\.venv\\Scripts\\python.exe tools/plot/plot_label_noise_summary.py --metric f1   # macro F1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

RESULTS = Path("outputs/label_noise/results.csv")
OUTPUT_DIR = Path("outputs/label_noise/figures")
METRICS = {"accuracy": ("test_accuracy", "Accuracy test (%)"), "f1": ("test_macro_f1", "Macro F1 test (%)")}
NOISE_TITLES = {"ncar": "Nhiễu đều (NCAR)", "truncated": "Nhiễu ở mẫu xa tâm lớp", "boundary": "Nhiễu sát biên SVM"}
BASELINE = "no_curriculum"
# chiến lược -> (tên hiển thị, màu, ký hiệu, kiểu đường)
STYLES = {
    BASELINE: ("Không curriculum", "#6b6b6b", "o", "--"),
    "ddcl_density": ("DDCL-Density", "#f47230", "s", "-"),
    "ddcl_point": ("DDCL-Point", "#257de0", "^", "-"),
}


def load_results():
    """
    Đọc kết quả và dùng mốc sạch làm điểm 0% cho cả ba loại nhiễu.

    Trả về:
        DataFrame mỗi dòng một run, `noise_rate` tính bằng %.
    """
    results = pd.read_csv(RESULTS)
    clean = results[results.noise_type == "clean"]
    merged = pd.concat([results[results.noise_type != "clean"],
                        *[clean.assign(noise_type=name) for name in NOISE_TITLES]])
    return merged.assign(noise_rate=(100 * merged.noise_rate).round().astype(int))


def paired_gain(results, noise_type, strategy, column):
    """
    Chênh lệch của một chiến lược so với no_curriculum theo từng mức nhiễu.

    Tham số:
        results: kết quả của `load_results`.
        noise_type: loại nhiễu.
        strategy: chiến lược cần so.
        column: cột chỉ số.

    Trả về:
        rates: các mức nhiễu (%).
        mean: trung bình chênh lệch (điểm %).
        half: nửa độ rộng khoảng tin cậy 95% (phân phối t).
    """
    part = results[results.noise_type == noise_type]
    wide = part.pivot_table(index=["noise_rate", "dataset", "seed"], columns="strategy", values=column)
    gain = 100 * (wide[strategy] - wide[BASELINE])
    stats = gain.groupby(level="noise_rate").agg(["mean", "std", "count"])
    half = student_t.ppf(0.975, stats["count"] - 1) * stats["std"] / np.sqrt(stats["count"])
    return stats.index.to_numpy(), stats["mean"].to_numpy(), half.to_numpy()


def tidy(ax):
    """Định dạng chung cho một ô: lưới ngang mờ, bỏ khung trên và phải."""
    ax.set_xticks([0, 5, 10, 20, 30])
    ax.set_xlim(-1.8, 31.8)
    ax.grid(axis="y", color="#ebebeb", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b0b0b0")
    ax.tick_params(colors="#404040", length=0, pad=6)


def main():
    """Vẽ hình 2 hàng x 3 cột và lưu dạng PNG và SVG."""
    parser = argparse.ArgumentParser(description="Hình tổng hợp thực nghiệm nhiễu nhãn")
    parser.add_argument("--metric", choices=METRICS, default="accuracy")
    metric = parser.parse_args().metric
    column, ylabel = METRICS[metric]
    results = load_results()

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold"})
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey="row",
                                gridspec_kw={"height_ratios": [2.1, 1]})
    for col, (noise_type, title) in enumerate(NOISE_TITLES.items()):
        top, bottom = axes[0, col], axes[1, col]
        means = 100 * results[results.noise_type == noise_type].groupby(["strategy", "noise_rate"])[column].mean()
        for strategy, (label, color, marker, line) in STYLES.items():
            series = means.loc[strategy]
            top.plot(series.index, series.values, color=color, marker=marker, linestyle=line, linewidth=2.4,
                     markersize=8, markeredgecolor="white", markeredgewidth=1.2, label=label)
        bottom.axhline(0, color=STYLES[BASELINE][1], linestyle="--", linewidth=1.6)
        for strategy, offset in (("ddcl_density", -0.5), ("ddcl_point", 0.5)):
            _, color, marker, _ = STYLES[strategy]
            rates, mean, half = paired_gain(results, noise_type, strategy, column)
            bottom.errorbar(rates + offset, mean, yerr=half, fmt=marker, color=color, markersize=7,
                            markeredgecolor="white", markeredgewidth=1, elinewidth=2, capsize=0, alpha=0.95)
        top.set_title(title, pad=10)
        bottom.set_xlabel("Tỷ lệ nhiễu trong tập train (%)")
        tidy(top)
        tidy(bottom)
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel("DDCL trừ không\ncurriculum (điểm %)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
                  fontsize=12, handlelength=3)
    figure.text(0.5, 0.005, "Trung bình 5 dataset × 5 seed. Hàng dưới: chênh lệch ghép cặp, khoảng tin cậy 95%.",
                ha="center", color="#555555", fontsize=10)
    figure.align_ylabels(axes[:, 0])
    figure.tight_layout(rect=(0, 0.025, 1, 0.945), h_pad=1.6, w_pad=1.8)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        figure.savefig(OUTPUT_DIR / f"summary_{metric}.{suffix}", dpi=250)
    plt.close(figure)


if __name__ == "__main__":
    main()
