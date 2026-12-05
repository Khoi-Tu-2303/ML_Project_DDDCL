"""
Vẽ train loss theo epoch của 3 chiến lược cho một ô (dataset, loại nhiễu, mức nhiễu).

Đường là trung bình qua seed 0..4, dải mờ là khoảng từ seed thấp nhất đến cao nhất.
Train loss tính trên nhãn train đã bị nhiễu. Dữ liệu đọc từ `trace.jsonl` của các run đã chạy.
Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_noise_train_loss.py --dataset liver --noise ncar --rate 30
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUTPUT_DIR = Path("outputs/label_noise/figures")
SEEDS = range(5)
NOISE_NAMES = {"ncar": "nhiễu đều (NCAR)", "truncated": "nhiễu ở mẫu xa tâm lớp", "boundary": "nhiễu sát biên SVM"}
# chiến lược -> (tên hiển thị, màu, kiểu đường)
STYLES = {
    "no_curriculum": ("Không curriculum", "#6b6b6b", "--"),
    "ddcl_density": ("DDCL-Density", "#f47230", "-"),
    "ddcl_point": ("DDCL-Point", "#257de0", "-"),
}


def load_curves(dataset, noise, rate, strategy, key="train_loss"):
    """
    Đọc một đại lượng theo epoch của các seed.

    Tham số:
        dataset, noise, rate, strategy: định danh ô; `rate` tính bằng %.
        key: khóa trong `trace.jsonl`.

    Trả về:
        epochs: mảng số epoch.
        values: shape (số seed, số epoch).
    """
    name = f"{noise}_{rate:02d}"
    curves = []
    for seed in SEEDS:
        path = Path("outputs/label_noise") / name / f"{dataset}_{strategy}_s{seed}_noise_{name}" / "trace.jsonl"
        # Run bị ngắt rồi chạy tiếp có thể ghi lặp một epoch: giữ dòng ghi sau cùng
        rows = {row["epoch"]: row[key] for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        curves.append([rows[epoch] for epoch in sorted(rows)])
    return np.arange(1, len(curves[0]) + 1), np.array(curves)


def draw_with_inset(dataset, noise, rate, start):
    """
    Vẽ một hình train loss toàn bộ epoch, kèm một ô phóng to các epoch cuối.

    Chỉ vẽ đường trung bình qua các seed (không vẽ dải) để hình thoáng.

    Tham số:
        dataset, noise, rate: định danh ô; `rate` tính bằng %.
        start: epoch bắt đầu của ô phóng to.
    """
    figure, ax = plt.subplots(figsize=(10, 6))
    inset = ax.inset_axes([0.36, 0.43, 0.61, 0.52])
    highest = under_inset = 0.0
    for strategy, (label, color, line) in STYLES.items():
        epochs, values = load_curves(dataset, noise, rate, strategy)
        mean = values.mean(axis=0)
        window = epochs >= start
        highest = max(highest, mean[window].max())
        under_inset = max(under_inset, mean[epochs >= 70].max())
        ax.plot(epochs, mean, color=color, linestyle=line, linewidth=2, label=label)
        inset.plot(epochs[window], mean[window], color=color, linestyle=line, linewidth=2)
    ax.set_xlim(0, epochs[-1] + 2)
    ax.set_ylim(0, max(0.85, under_inset / 0.37))  # chừa chỗ để ô phóng to không đè lên các đường
    inset.set_xlim(start, epochs[-1])
    inset.set_ylim(0, 1.08 * highest)
    inset.set_title(f"Phóng to epoch {start}–{epochs[-1]}", fontsize=11)
    inset.tick_params(labelsize=9)
    for target in (ax, inset):
        target.grid(axis="y", color="#ebebeb", linewidth=1)
        target.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in inset.spines.values():
        spine.set_color("#8a8a8a")
    ax.indicate_inset_zoom(inset, edgecolor="#555555", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.set_title(f"{dataset}, {NOISE_NAMES[noise]} {rate}%", fontsize=14, fontweight="bold", pad=10)
    figure.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / f"train_loss_{dataset}_{noise}_{rate:02d}_inset.png", dpi=220)
    plt.close(figure)


def main():
    """Vẽ train loss với trục tung tuyến tính và logarit, lưu PNG và in giá trị tại vài epoch."""
    parser = argparse.ArgumentParser(description="Vẽ train loss của thực nghiệm nhiễu nhãn")
    parser.add_argument("--dataset", default="liver")
    parser.add_argument("--noise", choices=NOISE_NAMES, default="ncar")
    parser.add_argument("--rate", type=int, default=30)
    parser.add_argument("--start", type=int, default=1, help="Chỉ vẽ từ epoch này (phóng to phần cuối)")
    parser.add_argument("--inset", type=int, metavar="EPOCH", help="Một hình toàn cục kèm ô phóng to từ epoch này")
    args = parser.parse_args()
    if args.inset:
        draw_with_inset(args.dataset, args.noise, args.rate, args.inset)
        return

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    highest = 0.0
    for strategy, (label, color, line) in STYLES.items():
        epochs, values = load_curves(args.dataset, args.noise, args.rate, strategy)
        window = epochs >= args.start
        epochs, values = epochs[window], values[:, window]
        highest = max(highest, values.mean(axis=0).max())
        for ax in axes:
            ax.plot(epochs, values.mean(axis=0), color=color, linestyle=line, linewidth=2, label=label)
            ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=color, alpha=0.12, linewidth=0)
        mean = values.mean(axis=0)
        print(f"{strategy:14s} epoch {epochs[0]}-{epochs[-1]}: trung bình {mean.mean():.3f}, trung vị {np.median(mean):.3f}, "
              f"cao nhất {mean.max():.3f}, epoch cuối {mean[-1]:.3f}")
    axes[1].set_yscale("log")
    if args.start > 1:
        axes[0].set_ylim(0, 1.1 * highest)  # theo đường trung bình; dải giữa các seed có thể vượt khung
        for ax in axes:
            ax.set_xlim(args.start, epochs[-1])
    for ax, title in zip(axes, ("Thang tuyến tính", "Thang logarit")):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train loss")
        ax.grid(axis="y", color="#ebebeb", linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"{args.dataset}, {NOISE_NAMES[args.noise]} {args.rate}%", fontsize=14, fontweight="bold")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    zoom = f"_from{args.start}" if args.start > 1 else ""
    figure.savefig(OUTPUT_DIR / f"train_loss_{args.dataset}_{args.noise}_{args.rate:02d}{zoom}.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
