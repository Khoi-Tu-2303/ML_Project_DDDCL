"""Vẽ haberman trên 3 đặc trưng gốc (không PCA, không chuẩn hóa).

Dùng:  python tools/plot/plot_haberman_3d.py          # lưu PNG gồm 4 góc nhìn
       python tools/plot/plot_haberman_3d.py --show   # mở cửa sổ xoay được bằng chuột
Đầu vào : hf_release/ (bản dataset cục bộ). Chạy từ thư mục gốc repo.
Đầu ra  : outputs/figures/pca_small/haberman_3d.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from dddcl.data.hf import DatasetBundle, load_dataset_from_release

OUT_PATH = Path("outputs/figures/pca_small/haberman_3d.png")
COLORS = ["#257de0", "#f47230"]
INK, INK2 = "#0b0b0b", "#52514e"
# (góc ngẩng, góc phương vị, tiêu đề)
VIEWS = [(22, -60, "Nhìn nghiêng"), (22, 30, "Nhìn nghiêng, xoay 90°"),
         (90, -90, "Nhìn từ trên xuống"), (0, -90, "Nhìn ngang")]


def plot_view(ax, bundle: DatasetBundle, elev: float, azim: float, title: str) -> None:
    """Vẽ một góc nhìn 3D của dataset.

    Tham số:
        ax: trục 3D.
        bundle: dataset đã nạp, có đúng 3 đặc trưng.
        elev, azim: góc ngẩng và góc phương vị.
        title: tiêu đề ô.
    """
    x, y, z = (bundle.frame[c].to_numpy() for c in bundle.feature_columns)
    labels = bundle.y.to_numpy()
    for value, color in enumerate(COLORS):
        mask = labels == value
        meaning = bundle.label_meanings.get(str(value), "")
        ax.scatter(x[mask], y[mask], z[mask], s=16, color=color, alpha=0.65, linewidths=0,
                   label=f"lớp {value}: {meaning} (n={mask.sum()})")
    names = bundle.feature_columns
    ax.set_xlabel(names[0], color=INK2)
    ax.set_ylabel(names[1], color=INK2)
    ax.set_zlabel(names[2], color=INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.view_init(elev=elev, azim=azim)
    # Trục bị nhìn thẳng thì ẩn vạch chia để chữ không đè lên nhau
    if elev == 90:
        ax.set_proj_type("ortho")
        ax.set_zticks([])
        ax.set_zlabel("")
    elif elev == 0:
        ax.set_proj_type("ortho")
        ax.set_yticks([])
        ax.set_ylabel("")
    ax.set_title(title, color=INK, fontsize=11)


def main() -> None:
    """Nạp haberman, vẽ rồi lưu PNG hoặc mở cửa sổ tương tác."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true", help="mở cửa sổ xoay được thay vì lưu PNG")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bundle = load_dataset_from_release(Path("hf_release"), "haberman")
    print(bundle.frame[bundle.feature_columns].describe().round(2))
    rows = bundle.frame[bundle.feature_columns]
    print("Số điểm trùng tọa độ:", int(rows.duplicated().sum()), "/", len(np.asarray(rows)))

    views = VIEWS[:1] if args.show else VIEWS
    fig = plt.figure(figsize=(9, 8) if args.show else (14, 12))
    for i, view in enumerate(views, start=1):
        ax = fig.add_subplot(1 if args.show else 2, 1 if args.show else 2, i, projection="3d")
        plot_view(ax, bundle, *view)
    handles, texts = ax.get_legend_handles_labels()
    fig.legend(handles, texts, loc="lower center", ncols=2, frameon=False, markerscale=1.6)
    fig.suptitle("haberman trên 3 đặc trưng gốc", color=INK, fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.07, top=0.93, wspace=0.08, hspace=0.1)

    if args.show:
        plt.show()
    else:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_PATH, dpi=140, facecolor="white")
        print("Đã lưu:", OUT_PATH)


if __name__ == "__main__":
    main()
