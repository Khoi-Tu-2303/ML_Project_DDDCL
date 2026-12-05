"""
Vẽ độ chính xác test theo tỷ lệ nhiễu nhãn: mỗi loại nhiễu một biểu đồ, mỗi dataset một đường.

Biểu đồ theo dataset: mỗi điểm là trung bình qua 3 chiến lược và 5 seed. Biểu đồ theo chiến lược:
mỗi loại nhiễu một ảnh gồm 5 ô (mỗi dataset một ô, 3 đường là 3 chiến lược), trung bình 5 seed. Trục hoành là mức nhiễu đặt trước.
Đầu vào là `outputs/label_noise/results.csv` (do `tools/experiment/noise_run.py` ghi).
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_label_noise.py              # độ chính xác
    .\\.venv\\Scripts\\python.exe tools/plot/plot_label_noise.py --metric f1  # macro F1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("outputs/label_noise/results.csv")
OUTPUT_DIR = Path("outputs/label_noise/figures")
NOISE_TITLES = {
    "ncar": "NCAR (nhiễu đều)",
    "truncated": "NNAR cắt cụt (mẫu xa tâm lớp)",
    "boundary": "NNAR theo biên SVM",
}
# Tên chọn trên dòng lệnh -> (cột trong results.csv, nhãn trục tung, tiền tố tên file)
METRICS = {
    "accuracy": ("test_accuracy", "Độ chính xác test (%)", ""),
    "f1": ("test_macro_f1", "Macro F1 trên test (%)", "f1_"),
}
# Màu và ký hiệu gắn cố định với dataset
DATASET_STYLES = {
    "banknote": ("#257de0", "o"),
    "cancer": ("#f47230", "s"),
    "haberman": ("#00b894", "^"),
    "liver": ("#f2a600", "D"),
    "pima": ("#ee7fac", "v"),
}


# Màu và ký hiệu gắn cố định với chiến lược
STRATEGY_STYLES = {
    "no_curriculum": ("#257de0", "o"),
    "ddcl_density": ("#f47230", "s"),
    "ddcl_point": ("#00b894", "^"),
}


def mean_metric(results, column, keys=("noise_type", "dataset", "noise_rate")):
    """
    Tính trung bình (%) của một chỉ số test cho từng loại nhiễu, dataset và mức nhiễu.

    Tham số:
        results: bảng kết quả từng run, có mốc sạch ghi `noise_type == "clean"`.
        column: cột chỉ số cần lấy trung bình.
        keys: các cột giữ lại khi lấy trung bình.

    Trả về:
        Series chỉ mục theo `keys`. Mốc sạch được dùng làm điểm 0%
        cho cả ba loại nhiễu.
    """
    clean = results[results.noise_type == "clean"]
    noisy = results[results.noise_type != "clean"]
    merged = pd.concat([noisy, *[clean.assign(noise_type=name) for name in NOISE_TITLES]])
    return 100 * merged.groupby(list(keys))[column].mean()


def draw_panel(ax, accuracy, noise_type):
    """
    Vẽ một biểu đồ cho một loại nhiễu.

    Tham số:
        ax: trục matplotlib cần vẽ.
        accuracy: kết quả của `mean_metric`.
        noise_type: loại nhiễu cần vẽ.
    """
    for dataset, (color, marker) in DATASET_STYLES.items():
        series = accuracy.loc[noise_type, dataset]
        ax.plot(100 * series.index, series.values, color=color, marker=marker, linewidth=2,
                markersize=8, markeredgecolor="white", markeredgewidth=1, label=dataset)
    ax.set_title(NOISE_TITLES[noise_type], fontsize=12)
    ax.set_xlabel("Tỷ lệ nhiễu thêm vào (%)")
    ax.set_xticks([0, 5, 10, 20, 30])
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw_strategy_figures(accuracy, ylabel, prefix):
    """
    Ghi mỗi loại nhiễu một ảnh: 5 ô ứng với 5 dataset, 3 đường ứng với 3 chiến lược.

    Trục tung của cùng một dataset được giữ giống nhau ở cả ba ảnh để so sánh được giữa các loại nhiễu.

    Tham số:
        accuracy: Series chỉ số, chỉ mục (noise_type, dataset, strategy, noise_rate), đơn vị %.
        ylabel: nhãn trục tung.
        prefix: tiền tố tên file ảnh.
    """
    for noise_type, title in NOISE_TITLES.items():
        figure, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        for ax, dataset in zip(axes.flat, DATASET_STYLES):
            for strategy, (color, marker) in STRATEGY_STYLES.items():
                series = accuracy.loc[noise_type, dataset, strategy]
                ax.plot(100 * series.index, series.values, color=color, marker=marker, linewidth=2,
                        markersize=7, markeredgecolor="white", markeredgewidth=1, label=strategy)
            values = accuracy.xs(dataset, level="dataset")
            margin = 0.08 * (values.max() - values.min())
            ax.set_ylim(values.min() - margin, values.max() + margin)
            ax.set_title(dataset, fontsize=12)
            ax.set_xlabel("Tỷ lệ nhiễu thêm vào (%)")
            ax.set_ylabel(ylabel)
            ax.set_xticks([0, 5, 10, 20, 30])
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        legend_ax = axes.flat[len(DATASET_STYLES)]
        legend_ax.axis("off")
        legend_ax.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=12)
        figure.suptitle(title, fontsize=14)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{prefix}strategies_{noise_type}.png", dpi=180)
        plt.close(figure)


def draw_dataset_figures(values, ylabel, prefix, noise_type=None, limits=None):
    """
    Ghi mỗi dataset một biểu đồ riêng, 3 đường ứng với 3 chiến lược.

    Tham số:
        values: Series chỉ số, chỉ mục (dataset, strategy, noise_rate), đơn vị %.
        ylabel: nhãn trục tung.
        prefix: tiền tố tên file ảnh.
        noise_type: loại nhiễu của `values`; None nghĩa là đã lấy trung bình qua 3 loại.
        limits: dict dataset -> (min, max) của trục tung; None thì tự chỉnh theo dữ liệu.
    """
    name = f"{noise_type}_" if noise_type else ""
    for dataset in DATASET_STYLES:
        figure, ax = plt.subplots(figsize=(6.4, 4.6))
        for strategy, (color, marker) in STRATEGY_STYLES.items():
            series = values.loc[dataset, strategy]
            ax.plot(100 * series.index, series.values, color=color, marker=marker, linewidth=2,
                    markersize=8, markeredgecolor="white", markeredgewidth=1, label=strategy)
        ax.set_title(f"{dataset}: {NOISE_TITLES[noise_type]}" if noise_type else dataset, fontsize=13)
        if limits:
            ax.set_ylim(limits[dataset])
        ax.set_xlabel("Tỷ lệ nhiễu thêm vào (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 5, 10, 20, 30])
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{prefix}dataset_{name}{dataset}.png", dpi=200)
        plt.close(figure)


def draw_overall_figure(values, ylabel, prefix):
    """
    Ghi một ảnh gồm 3 ô (mỗi loại nhiễu một ô), 3 đường là 3 chiến lược, trung bình qua 5 dataset.

    Tham số:
        values: Series chỉ số, chỉ mục (noise_type, strategy, noise_rate), đơn vị %.
        ylabel: nhãn trục tung.
        prefix: tiền tố tên file ảnh.
    """
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (noise_type, title) in zip(axes, NOISE_TITLES.items()):
        for strategy, (color, marker) in STRATEGY_STYLES.items():
            series = values.loc[noise_type, strategy]
            ax.plot(100 * series.index, series.values, color=color, marker=marker, linewidth=2,
                    markersize=8, markeredgecolor="white", markeredgewidth=1, label=strategy)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Tỷ lệ nhiễu thêm vào (%)")
        ax.set_xticks([0, 5, 10, 20, 30])
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(OUTPUT_DIR / f"{prefix or 'accuracy_'}overall.png", dpi=200)
    plt.close(figure)


def main():
    """Ghi các biểu đồ theo dataset, theo chiến lược và bảng số liệu đi kèm."""
    parser = argparse.ArgumentParser(description="Vẽ kết quả thực nghiệm nhiễu nhãn")
    parser.add_argument("--metric", choices=METRICS, default="accuracy", help="Chỉ số vẽ trên trục tung")
    column, ylabel, prefix = METRICS[parser.parse_args().metric]
    results = pd.read_csv(RESULTS)
    accuracy = mean_metric(results, column)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    by_strategy = mean_metric(results, column, ("noise_type", "dataset", "strategy", "noise_rate"))
    draw_strategy_figures(by_strategy, ylabel, prefix)
    draw_overall_figure(mean_metric(results, column, ("noise_type", "strategy", "noise_rate")), ylabel, prefix)
    draw_dataset_figures(mean_metric(results, column, ("dataset", "strategy", "noise_rate")), ylabel, prefix)
    # Cùng một dataset dùng chung trục tung ở cả ba loại nhiễu
    bounds = by_strategy.groupby("dataset").agg(["min", "max"])
    limits = {name: (low - 0.08 * (high - low), high + 0.08 * (high - low))
              for name, (low, high) in bounds.iterrows()}
    for noise_type in NOISE_TITLES:
        draw_dataset_figures(by_strategy.loc[noise_type], ylabel, prefix, noise_type, limits)
    by_strategy.unstack("noise_rate").round(2).to_csv(OUTPUT_DIR / f"{prefix}strategies.csv")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, noise_type in zip(axes, NOISE_TITLES):
        draw_panel(ax, accuracy, noise_type)
    axes[0].set_ylabel(ylabel)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(OUTPUT_DIR / f"{prefix or 'accuracy_'}vs_noise.png", dpi=200)
    plt.close(figure)

    limits = (accuracy.min() - 3, 102)
    for noise_type in NOISE_TITLES:
        figure, ax = plt.subplots(figsize=(6.4, 4.8))
        draw_panel(ax, accuracy, noise_type)
        ax.set_ylim(limits)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, fontsize=9)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{prefix or 'accuracy_'}vs_noise_{noise_type}.png", dpi=200)
        plt.close(figure)

    table = accuracy.unstack("noise_rate").round(2)
    table.to_csv(OUTPUT_DIR / f"{prefix or 'accuracy_'}vs_noise.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
