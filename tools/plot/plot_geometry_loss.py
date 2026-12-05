"""Vẽ train loss của No Curriculum, DDCL-Density, DDCL-Point trên 4 dataset trong outputs/geometry_score.

Đường là trung bình theo seed, dải mờ là ±1 độ lệch chuẩn. Chỉ đọc run đã xong.
Đầu ra: outputs/geometry_score_figures/train_loss.png (thang tuyến tính) và train_loss_log.png (thang log).

Usage (chạy từ gốc repo):
  python tools/plot/plot_geometry_loss.py              # trung bình mọi seed
  python tools/plot/plot_geometry_loss.py --seed 1     # một seed, file có hậu tố _s1
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt  # backend Agg đã được đặt khi import plot_empirical_loss

import plot_empirical_loss as base

base.RUNS = Path("outputs/geometry_score")
OUT = Path("outputs/geometry_score_figures")
DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic"]
REPORT_EPOCHS = (1, 10, 50, 200)


def main() -> None:
    """Vẽ hai hình 2x2 và in train loss trung bình tại vài epoch."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, help="chỉ vẽ một seed (mặc định: trung bình mọi seed)")
    seed = parser.parse_args().seed
    suffix = "" if seed is None else f"_s{seed}"
    curves = base.load_curves(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    for scale, filename in [("linear", f"train_loss{suffix}.png"), ("log", f"train_loss_log{suffix}.png")]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
        for ax, dataset in zip(axes.flat, DATASETS):
            base.draw(ax, curves[dataset], "train_loss")
            if scale == "log":
                # Dải mean - std có thể âm nên trên thang log chỉ giữ đường trung bình
                for band in list(ax.collections):
                    band.remove()
                ax.set_yscale("log")
                ax.relim()
                ax.autoscale_view()
            seeds = sorted({len(c["train_loss"]) for c in curves[dataset].values()})
            ax.set_title(f"{dataset} ({'/'.join(map(str, seeds))} seed)", fontsize=11)
        note = "trung bình theo seed, dải ±1 std" if scale == "linear" else "trung bình theo seed, thang log"
        if seed is not None:
            note = f"seed {seed}" + (", thang log" if scale == "log" else "")
        fig.suptitle(f"Train loss: {note}")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(OUT / filename, dpi=150)
        plt.close(fig)
        print("Đã lưu:", OUT / filename)

    for dataset in DATASETS:
        for strategy, c in curves[dataset].items():
            loss = c["train_loss"]
            print(f"{dataset:26s} {strategy:14s} n={len(loss)} epochs={loss.shape[1]} "
                  + " ".join(f"e{e}={loss[:, e - 1].mean():.4f}" for e in REPORT_EPOCHS))


if __name__ == "__main__":
    main()
