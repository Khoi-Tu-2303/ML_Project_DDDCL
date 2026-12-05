"""
Đường train loss của các thứ tự học trong `outputs/oracle_order/` (do `tools/experiment/oracle_order_run.py` ghi).

Loss đo trên toàn bộ train ở chế độ eval sau mỗi epoch, lấy trung vị 30 seed (ít bị các đợt loss vọt của
vài seed kéo lệch hơn trung bình). Trái: 50 epoch đầu; phải: cả 200 epoch. Chạy từ thư mục gốc:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_oracle_loss.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from oracle_order_run import CONFIG_PATH, OUT, STYLES, load_runs, runner  # noqa: E402

FIGURE = OUT / "figures" / "train_loss_median.png"
FIGURE_THREE = OUT / "figures" / "train_loss_three_scores.png"
# hình ba đường: hai điểm DDCL và độ khó 1 - p(y|x) lấy từ mạng đã huấn luyện trước (dễ -> khó)
THREE = {"ddcl_point": ("DDCL Point", "#00b894", "-"),
         "ddcl_density": ("DDCL Density", "#6a4ce2", "-"),
         "oracle_easy": ("Độ khó 1 − p(y|x) từ mạng đã huấn luyện", "#257de0", "-")}


FIGURE_LOSS_ACCURACY = OUT / "figures" / "loss_accuracy_four.png"


def draw(median, styles: dict, path: Path, title: str) -> None:
    """Vẽ trung vị train loss của các biến thể trong `styles`: 50 epoch đầu và cả 200 epoch."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for ax, last, panel in zip(axes, (50, 200), ("50 epoch đầu", "Cả 200 epoch")):
        for variant, (label, color, line) in styles.items():
            values = median.loc[variant].loc[:last]
            ax.plot(values.index, np.maximum(values.to_numpy(), 1e-7), color=color, linestyle=line,
                    linewidth=2, label=label)
        ax.set_yscale("log")
        ax.set_title(panel, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.grid(color="#e8e8e8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Train loss (eval), trung vị 30 seed, thang log")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.savefig(path, dpi=200)
    plt.close(figure)


FIGURE_POSTER = Path("outputs/poster_score/F6_train_loss")
# hình poster: ba cách chấm độ khó, kèm mốc No Curriculum cùng kiểu batch cố định; màu DDCL trùng hình F5
POSTER = {"nc_fixed": ("No Curriculum", "#191919", "--"),
          "ddcl_point": ("DDCL Point", "#257de0", "-"),
          "ddcl_density": ("DDCL Density", "#f47230", "-"),
          "oracle_easy": ("Độ khó từ dự đoán của mạng", "#00b894", "-")}


def draw_poster(median) -> None:
    """Hình cho poster (PNG 300 dpi và SVG), không tiêu đề: trung vị train loss 50 epoch đầu và cả 200 epoch."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, last in zip(axes, (50, 200)):
        for variant, (label, color, line) in POSTER.items():
            values = median.loc[variant].loc[:last]
            ax.plot(values.index, values.to_numpy(), color=color, linestyle=line, linewidth=2, label=label)
        ax.set_yscale("log")
        ax.set_xlabel(f"Epoch (1–{last})")
        ax.grid(color="#e8e8e8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Train loss (trung vị 30 seed, thang log)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    FIGURE_POSTER.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(FIGURE_POSTER.with_suffix(suffix), dpi=300)
    plt.close(figure)


def draw_loss_accuracy(curves) -> None:
    """Bốn đường của `POSTER`: train loss (trung vị) và validation accuracy (trung bình) qua 30 seed."""
    grouped = curves.groupby(["variant", "epoch"])
    rows = [(grouped.train_eval_loss.median(), "Train loss (trung vị, thang log)", 1.0, True),
            (grouped.val_accuracy.mean(), "Validation accuracy (%, trung bình)", 100.0, False)]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row", layout="constrained")
    for row, (series, label_y, scale, log) in enumerate(rows):
        for ax, last in zip(axes[row], (50, 200)):
            for variant, (label, color, line) in POSTER.items():
                values = scale * series.loc[variant].loc[:last]
                ax.plot(values.index, values.to_numpy(), color=color, linestyle=line, linewidth=2, label=label)
            if log:
                ax.set_yscale("log")
            else:
                lowest = min(series.loc[list(POSTER)].min() * scale, 60)
                ax.set_ylim(5 * (lowest // 5), 95)
            ax.set_xlabel(f"Epoch (1–{last})")
            ax.grid(color="#e8e8e8")
            ax.spines[["top", "right"]].set_visible(False)
        axes[row, 0].set_ylabel(label_y)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle("clean1, 30 seed", fontsize=13)
    figure.savefig(FIGURE_LOSS_ACCURACY, dpi=200)
    plt.close(figure)
    table = rows[1][0].unstack().loc[list(POSTER), [1, 5, 10, 20, 50, 100, 200]]
    print("Validation accuracy (%)")
    print((100 * table).to_string(float_format="%.1f"))


def draw_zoom(curves, path: Path, first: int = 150, title: str = "clean1, 30 seed") -> None:
    """
    Bốn đường của `POSTER` trên cả 200 epoch, mỗi trục kèm một ô phóng to từ epoch `first` đến cuối.

    Tham số:
        curves: bảng mỗi dòng một (biến thể, seed, epoch).
        path: file PNG cần ghi.
        first: epoch đầu của ô phóng to.
    """
    grouped = curves.groupby(["variant", "epoch"])
    panels = [(grouped.train_eval_loss.mean(), "Train loss (trung bình)", True, [0.36, 0.40, 0.60, 0.52]),
              (100 * grouped.val_accuracy.mean(), "Validation accuracy (%, trung bình)", False,
               [0.36, 0.09, 0.60, 0.52])]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, (series, label_y, is_loss, box) in zip(axes, panels):
        inset = ax.inset_axes(box)
        for variant, (label, color, line) in POSTER.items():
            values = series.loc[variant]
            ax.plot(values.index, values.to_numpy(), color=color, linestyle=line, linewidth=2, label=label)
            tail = values.loc[first:]
            inset.plot(tail.index, tail.to_numpy(), color=color, linestyle=line, linewidth=1.8)
        tails = series.loc[list(POSTER)]
        tails = tails[tails.index.get_level_values("epoch") >= first]
        if is_loss:
            ax.set_ylim(bottom=-0.01)
            inset.set_ylim(0, tails.max() * 1.1)
        else:
            highest = series.loc[list(POSTER)].max()
            ax.set_ylim(5 * (min(series.loc[list(POSTER)].min(), 60) // 5), 95 if highest <= 95 else 101)
            inset.set_ylim(tails.min() - 0.5, tails.max() + 0.5)
        inset.set_xlim(first, curves.epoch.max())
        inset.set_title(f"Phóng to epoch {first}–{curves.epoch.max()}", fontsize=10)
        inset.tick_params(labelsize=9)
        inset.grid(color="#e8e8e8")
        ax.indicate_inset_zoom(inset, edgecolor="#777777")
        ax.set_xlim(0, curves.epoch.max() + 2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label_y)
        ax.grid(color="#e8e8e8")
        ax.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.savefig(path, dpi=300)
    plt.close(figure)


def main() -> None:
    """Vẽ các hình và in trung vị loss tại một số epoch."""
    _, curves = load_runs(runner.load_yaml_or_json_config(CONFIG_PATH))
    median = curves.groupby(["variant", "epoch"]).train_eval_loss.median()
    draw(median, STYLES, FIGURE, "clean1: train loss theo thứ tự học")
    draw(median, THREE, FIGURE_THREE, "clean1: học từ dễ đến khó theo ba cách chấm độ khó")
    draw_poster(median)
    draw_loss_accuracy(curves)
    print(median.unstack().loc[list(STYLES), [1, 2, 5, 10, 20, 30, 50, 100, 200]].to_string(float_format="%.2g"))


if __name__ == "__main__":
    main()
