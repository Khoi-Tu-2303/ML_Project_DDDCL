"""
Vẽ chênh lệch (nhãn nhiễu - nhãn sạch) của 5 ô đã chạy đủ 30 seed, so với kết quả 5 seed đầu.

Mỗi điểm là trung bình chênh lệch theo cặp cùng seed, thanh ngang là khoảng tin cậy 95% (phân phối t).
5 ô này được chọn vì tăng ở 5 seed đầu, nên không đại diện cho toàn bộ thực nghiệm.
Script chỉ đọc kết quả đã có. Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_noise_30seed.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

OUTPUT_DIR = Path("outputs/label_noise/figures")
# (loại nhiễu, mức %, dataset, chiến lược, nhãn hiển thị)
CELLS = [
    ("boundary", 30, "liver", "ddcl_density", "liver, ddcl_density\nbiên SVM 30%"),
    ("truncated", 20, "liver", "no_curriculum", "liver, no_curriculum\ncắt cụt 20%"),
    ("truncated", 20, "liver", "ddcl_point", "liver, ddcl_point\ncắt cụt 20%"),
    ("truncated", 20, "haberman", "no_curriculum", "haberman, no_curriculum\ncắt cụt 20%"),
    ("boundary", 30, "pima", "ddcl_point", "pima, ddcl_point\nbiên SVM 30%"),
]
METRICS = [("test_accuracy", "Độ chính xác test"), ("test_macro_f1", "Macro F1 test")]
GROUPS = [(5, "seed 0–4", "#257de0", "o", -0.14), (30, "seed 0–29", "#f47230", "s", 0.14)]


def paired_differences(noise_type, rate, dataset, strategy, metric):
    """
    Đọc chênh lệch (nhiễu - sạch) theo từng seed 0..29 của một ô.

    Tham số:
        noise_type, rate: loại và mức nhiễu (%).
        dataset, strategy: định danh ô.
        metric: khóa trong `metrics.json`.

    Trả về:
        Mảng 30 chênh lệch, đơn vị điểm phần trăm.
    """
    name = f"{noise_type}_{rate:02d}"
    differences = []
    for seed in range(30):
        prefix = f"{dataset}_{strategy}_s{seed}"
        noisy = Path("outputs/label_noise") / name / f"{prefix}_noise_{name}" / "metrics.json"
        clean = Path("outputs/geometry_score") / f"{prefix}_geometry_score" / "metrics.json"
        differences.append(100 * (json.loads(noisy.read_text(encoding="utf-8"))[metric]
                                  - json.loads(clean.read_text(encoding="utf-8"))[metric]))
    return np.array(differences)


def summarize():
    """
    Tổng hợp trung bình và nửa độ rộng khoảng tin cậy 95% cho mọi ô, chỉ số và nhóm seed.

    Trả về:
        DataFrame, mỗi dòng một (ô, chỉ số, số seed).
    """
    rows = []
    for index, (noise_type, rate, dataset, strategy, _) in enumerate(CELLS):
        for metric, _ in METRICS:
            differences = paired_differences(noise_type, rate, dataset, strategy, metric)
            for n_seeds, *_ in GROUPS:
                x = differences[:n_seeds]
                half = student_t.ppf(0.975, n_seeds - 1) * x.std(ddof=1) / np.sqrt(n_seeds)
                rows.append({"cell": index, "noise_type": noise_type, "noise_rate": rate, "dataset": dataset,
                             "strategy": strategy, "metric": metric, "n_seeds": n_seeds,
                             "mean_diff": x.mean(), "ci95_half": half})
    return pd.DataFrame(rows)


def main():
    """Vẽ một ảnh hai ô (accuracy, macro F1) và ghi bảng số liệu đi kèm."""
    summary = summarize()
    positions = np.arange(len(CELLS))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, sharex=True)
    for ax, (metric, title) in zip(axes, METRICS):
        for n_seeds, label, color, marker, offset in GROUPS:
            part = summary[(summary.metric == metric) & (summary.n_seeds == n_seeds)].sort_values("cell")
            ax.errorbar(part.mean_diff, positions + offset, xerr=part.ci95_half, fmt=marker, color=color,
                        markersize=8, linewidth=2, capsize=3, label=label)
        ax.axvline(0, color="#555555", linewidth=1)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Nhiễu trừ sạch (điểm %)")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, [cell[-1] for cell in CELLS])
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "noise_5seed_vs_30seed.png", dpi=200)
    plt.close(figure)
    summary.drop(columns="cell").round(2).to_csv(OUTPUT_DIR / "noise_5seed_vs_30seed.csv", index=False)
    print(summary.drop(columns=["noise_type", "noise_rate"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
