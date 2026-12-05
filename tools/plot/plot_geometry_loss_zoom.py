"""Phóng to train loss quanh các epoch 1, 2, 5, 10, 50, 100 của các run trong outputs/geometry_score.

Mỗi hàng một dataset, mỗi cột một epoch. Đường là trung bình theo seed trong cửa sổ ±2 epoch; trục y
của từng ô được co sát vào dữ liệu nên KHÔNG so được độ cao giữa các ô. Giá trị ghi trong ô là trung
bình đúng tại epoch đó. Đầu ra: outputs/geometry_score_figures/train_loss_zoom.png.

Usage (chạy từ gốc repo):
  python tools/plot/plot_geometry_loss_zoom.py              # trung bình mọi seed
  python tools/plot/plot_geometry_loss_zoom.py --seed 1     # một seed, file có hậu tố _s1
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt  # backend Agg đã được đặt khi import plot_empirical_loss
import numpy as np
from matplotlib.ticker import MaxNLocator

import plot_empirical_loss as base
from plot_geometry_loss import DATASETS, OUT

base.RUNS = Path("outputs/geometry_score")
EPOCHS = (1, 2, 5, 10, 50, 100)
HALF_WINDOW = 2
MARKERS = {"no_curriculum": "o", "ddcl_density": "s", "ddcl_point": "^"}


def zoom_panel(ax, per_strategy: dict, epoch: int) -> None:
    """Vẽ train loss trung bình quanh một epoch và ghi giá trị tại đúng epoch đó.

    Tham số:
        ax: trục để vẽ.
        per_strategy: {strategy: {"train_loss": mảng (n_seed, n_epoch)}}.
        epoch: epoch cần phóng to (đếm từ 1).
    """
    low, high = max(1, epoch - HALF_WINDOW), epoch + HALF_WINDOW
    x = np.arange(low, high + 1)
    lines = []
    for strategy, (name, color, style) in base.STRATEGIES.items():
        mean = per_strategy[strategy]["train_loss"].mean(axis=0)
        ax.plot(x, mean[low - 1:high], color=color, ls=style, lw=1.8, marker=MARKERS[strategy], ms=5, label=name)
        lines.append((mean[epoch - 1], color))
    # Giá trị xếp từ cao xuống thấp, cùng thứ tự với các đường tại epoch đang xét
    for row, (value, color) in enumerate(sorted(lines, reverse=True)):
        ax.text(0.97, 0.96 - 0.1 * row, f"{value:.4f}" if value >= 0.01 else f"{value:.5f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=color, fontweight="bold")
    ax.axvline(epoch, color="#9a9994", lw=0.9, ls=":")
    ax.margins(y=0.12)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + 0.5 * (top - bottom))  # chừa chỗ phía trên cho các giá trị
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(color="#e5e5e2", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def main() -> None:
    """Vẽ lưới dataset x epoch và in chênh lệch ghép cặp theo seed so với No Curriculum."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="chỉ vẽ một seed (mặc định: trung bình mọi seed)")
    seed = parser.parse_args().seed
    curves = base.load_curves(seed)
    label = "trung bình 30 seed" if seed is None else f"seed {seed}"
    path = OUT / ("train_loss_zoom.png" if seed is None else f"train_loss_zoom_s{seed}.png")
    fig, axes = plt.subplots(len(DATASETS), len(EPOCHS), figsize=(20, 12))
    for row, dataset in zip(axes, DATASETS):
        for ax, epoch in zip(row, EPOCHS):
            zoom_panel(ax, curves[dataset], epoch)
        row[0].set_ylabel(f"{dataset}\ntrain loss", fontsize=10)
    for ax, epoch in zip(axes[0], EPOCHS):
        ax.set_title(f"quanh epoch {epoch}", fontsize=12)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.suptitle(f"Train loss phóng to, {label} (trục y riêng cho từng ô)", fontsize=14)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Đã lưu:", path)

    print("DDCL trừ No Curriculum, cùng seed: chênh lệch trung bình (số seed DDCL có loss cao hơn)")
    for dataset in DATASETS:
        reference = curves[dataset]["no_curriculum"]["train_loss"]
        for strategy in ("ddcl_density", "ddcl_point"):
            diff = curves[dataset][strategy]["train_loss"] - reference
            cells = [f"e{e}: {diff[:, e - 1].mean():+.4f} ({(diff[:, e - 1] > 0).sum()})" for e in EPOCHS]
            print(f"{dataset:26s} {strategy:13s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
