"""
Vẽ kết quả thực nghiệm pacing (`tools/experiment/pacing_run.py`).

Hình 1 (`pacing_test.png`): chỉ số test trung bình của 3 chiến lược, không pacing và có pacing, kèm chênh lệch
ghép cặp theo seed và khoảng tin cậy 95%.
Hình 2 (`pacing_<val_accuracy|val_loss>.png`): đường validation trung bình theo số lần cập nhật (trục logarit),
vạch đứng là các mốc pool lớn lên.
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_pacing.py
    .\\.venv\\Scripts\\python.exe tools/plot/plot_pacing.py --metric f1 --curve val_loss
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
import pacing_run  # noqa: E402

OUTPUT_DIR = Path("outputs/pacing/figures")
METRICS = {"accuracy": ("test_accuracy", "Accuracy test (%)"), "f1": ("test_macro_f1", "Macro F1 test (%)"),
           "balanced": ("test_balanced_accuracy", "Balanced accuracy test (%)")}
CURVES = {"val_accuracy": ("Accuracy validation (%)", 100), "val_loss": ("Loss validation", 1)}
CONDITION_NAMES = {"clean": "nhãn sạch", "ncar_10": "nhiễu ngẫu nhiên 10%"}
# chiến lược -> (tên hiển thị, màu)
STYLES = {"no_curriculum": ("Thứ tự ngẫu nhiên", "#6b6b6b"), "ddcl_density": ("DDCL-Density", "#f47230"),
          "ddcl_point": ("DDCL-Point", "#257de0")}


def tidy(ax):
    """Định dạng chung cho một ô: lưới ngang mờ, bỏ khung trên và phải."""
    ax.grid(axis="y", color="#ebebeb", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b0b0b0")
    ax.tick_params(colors="#404040")


def save(figure, name):
    """Lưu hình dạng PNG và SVG vào `OUTPUT_DIR`."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        figure.savefig(OUTPUT_DIR / f"{name}.{suffix}", dpi=220)
    plt.close(figure)


def draw_test(base, metric):
    """
    Hình so sánh chỉ số test có và không pacing.

    Tham số:
        base: config của thực nghiệm.
        metric: khóa trong `METRICS`.
    """
    column, ylabel = METRICS[metric]
    results = pacing_run.collect(base)
    table = pacing_run.compare(results)
    table = table[(table.comparison == "pacing_vs_none") & (table.metric == column)]
    table = table.set_index(["condition", "dataset", "strategy"])

    datasets, conditions = base["datasets"], list(pacing_run.CONDITIONS)
    figure, axes = plt.subplots(len(datasets), len(conditions), figsize=(11, 7.6), sharey="row", squeeze=False)
    for row, dataset in enumerate(datasets):
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            lows, highs = [], []
            for x, (strategy, (_, color)) in enumerate(STYLES.items()):
                part = results[(results.condition == condition) & (results.dataset == dataset)
                               & (results.strategy == strategy)]
                means = []
                for pacing, offset, face in ((False, -0.16, "white"), (True, 0.16, color)):
                    values = 100 * part[part.pacing == pacing][column]
                    mean, sem = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
                    ax.errorbar(x + offset, mean, yerr=sem, fmt="o", color=color, markerfacecolor=face,
                                markersize=9, markeredgewidth=2, elinewidth=1.6, capsize=3)
                    lows.append(mean - sem)
                    highs.append(mean + sem)
                    means.append(mean)
                ax.plot([x - 0.16, x + 0.16], means, color=color, linewidth=1.2, alpha=0.6, zorder=1)
                stats = table.loc[(condition, dataset, strategy)]
                ax.annotate(f"{stats['diff']:+.1f} ± {stats.ci95_half:.1f}", (x, 0.03),
                            xycoords=("data", "axes fraction"), ha="center", fontsize=10, color="#303030")
            ax.set_xlim(-0.5, len(STYLES) - 0.5)
            ax.set_xticks(range(len(STYLES)), [label for label, _ in STYLES.values()])
            ax.set_title(f"{dataset}, {CONDITION_NAMES[condition]}", fontsize=12, fontweight="bold")
            tidy(ax)
            ax.lows, ax.highs = min(lows), max(highs)
        axes[row, 0].set_ylabel(ylabel)
        low, high = min(a.lows for a in axes[row]), max(a.highs for a in axes[row])
        axes[row, 0].set_ylim(low - 0.3 * (high - low) - 0.5, high + 0.12 * (high - low) + 0.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#303030", markerfacecolor=face, markersize=9,
                          markeredgewidth=2, label=label)
               for face, label in (("white", "Không pacing"), ("#303030", "Có pacing"))]
    figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=12)
    figure.text(0.5, 0.008, f"Trung bình {len(base['seeds'])} seed, thanh là sai số chuẩn. Số dưới mỗi cặp: "
                "có pacing trừ không pacing, ghép cặp theo seed, ± nửa khoảng tin cậy 95% (điểm %).",
                ha="center", color="#555555", fontsize=9.5)
    figure.tight_layout(rect=(0, 0.03, 1, 0.945), h_pad=2)
    save(figure, f"pacing_test_{metric}")


def load_curves(directory, suffix, dataset, strategy, seeds, key):
    """
    Đọc một đại lượng theo lượt của các seed.

    Tham số:
        directory, suffix: thư mục chứa run và hậu tố run id.
        dataset, strategy, seeds: định danh các run.
        key: khóa trong `trace.jsonl`.

    Trả về:
        updates: số lần cập nhật cộng dồn ở cuối mỗi lượt.
        values: shape (số seed, số lượt).
    """
    curves = []
    for seed in seeds:
        path = Path(directory) / f"{dataset}_{strategy}_s{seed}_{suffix}" / "trace.jsonl"
        # Run bị ngắt rồi chạy tiếp có thể ghi lặp một lượt: giữ dòng ghi sau cùng
        rows = {row["epoch"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        ordered = [rows[epoch] for epoch in sorted(rows)]
        curves.append([row[key] for row in ordered])
    return np.array([row["total_optimizer_steps"] for row in ordered]), np.array(curves)


def draw_curves(base, key):
    """
    Hình đường validation theo số lần cập nhật, một hàng cho mỗi (dataset, điều kiện).

    Tham số:
        base: config của thực nghiệm.
        key: `val_accuracy` hoặc `val_loss`.
    """
    ylabel, scale = CURVES[key]
    cases = [(d, c) for d in base["datasets"] for c in pacing_run.CONDITIONS]
    figure, axes = plt.subplots(len(cases), len(STYLES), figsize=(13, 2.7 * len(cases)), sharex="row",
                                sharey="row", squeeze=False)
    for row, (dataset, condition) in enumerate(cases):
        cfg = pacing_run.condition_config(base, condition)
        for col, (strategy, (label, color)) in enumerate(STYLES.items()):
            ax = axes[row, col]
            for directory, suffix, line, name in (
                    (*pacing_run.baseline_location(condition), "--", "Không pacing"),
                    (cfg["runs_dir"], cfg["tracking"]["run_suffix"], "-", "Có pacing")):
                updates, values = load_curves(directory, suffix, dataset, strategy, base["seeds"], key)
                ax.plot(updates, scale * values.mean(axis=0), linestyle=line, linewidth=1.8,
                        color=color if line == "-" else "#303030", label=name)
            steps_per_round = updates[0]
            first = 1 + pacing_run.PACING["step_length"]
            while pacing_run.pool_fraction(first - pacing_run.PACING["step_length"]) < 1:
                ax.axvline((first - 1) * steps_per_round, color="#a0a0a0", linestyle=":", linewidth=1)
                first += pacing_run.PACING["step_length"]
            ax.set_xscale("log")
            ax.set_xlim(steps_per_round, updates[-1])
            tidy(ax)
            if row == 0:
                ax.set_title(label, fontsize=13, fontweight="bold")
            if row == len(cases) - 1:
                ax.set_xlabel("Số lần cập nhật (thang logarit)")
        axes[row, 0].set_ylabel(f"{dataset}, {CONDITION_NAMES[condition]}\n{ylabel}", fontsize=10)
    handles = [plt.Line2D([], [], color="#303030", linestyle="--", label="Không pacing"),
               plt.Line2D([], [], color="#303030", linestyle="-", label="Có pacing (màu theo chiến lược)"),
               plt.Line2D([], [], color="#a0a0a0", linestyle=":", label="Pool lớn lên (20 → 30 → 45 → 67,5 → 100%)")]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (2.7 * len(cases))))
    save(figure, f"pacing_{key}")


def main():
    parser = argparse.ArgumentParser(description="Vẽ kết quả thực nghiệm pacing")
    parser.add_argument("--metric", choices=METRICS, default="accuracy")
    parser.add_argument("--curve", choices=CURVES, default="val_accuracy")
    args = parser.parse_args()
    base = pacing_run.runner.load_yaml_or_json_config(pacing_run.CONFIG_PATH)
    draw_test(base, args.metric)
    draw_curves(base, args.curve)


if __name__ == "__main__":
    main()
