"""Chiếu haberman, new_thyroid, banknote, breast_cancer_diagnostic lên 2D bằng PCA.

Dùng:  python tools/plot/plot_pca_small.py          (chạy từ thư mục gốc repo)
Đầu vào : hf_release/ (bản dataset cục bộ).
Đầu ra  : outputs/figures/pca_small/pca_<std|raw>.png, mỗi hình 4 ô, tô màu theo lớp.
          std = chuẩn hóa z-score trước PCA; raw = đặc trưng gốc (PCA chỉ trừ trung bình).

PCA fit trên toàn bộ dữ liệu, không dùng nhãn; chỉ phục vụ trực quan hóa.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from dddcl.data.hf import DatasetBundle, load_dataset_from_release

DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic"]
OUT_DIR = Path("outputs/figures/pca_small")
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def plot_dataset(ax: plt.Axes, bundle: DatasetBundle, standardize: bool) -> np.ndarray:
    """Fit PCA 2 chiều cho một dataset và vẽ lên ax.

    Tham số:
        ax: trục để vẽ.
        bundle: dataset đã nạp.
        standardize: True thì chuẩn hóa z-score trước PCA.
    Trả về:
        Tỉ lệ phương sai của PC1 và PC2.
    """
    values = bundle.frame[bundle.feature_columns].to_numpy()
    if standardize:
        values = StandardScaler().fit_transform(values)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(values)
    ratio = pca.explained_variance_ratio_

    labels = bundle.y.to_numpy()
    classes, counts = np.unique(labels, return_counts=True)
    # Vẽ lớp đông trước để lớp thiểu số không bị che
    for i in np.argsort(-counts):
        mask = labels == classes[i]
        meaning = bundle.label_meanings.get(str(classes[i]), "")
        name = f"lớp {classes[i]}" + (f": {meaning}" if meaning else "")
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, color=COLORS[classes[i]],
                   alpha=0.65, linewidths=0, label=f"{name} (n={counts[i]})")

    ax.set_title(f"{bundle.dataset_id}  (n={len(labels)}, d={len(bundle.feature_columns)}, "
                 f"giữ {ratio.sum():.1%} phương sai)", color=INK, fontsize=11)
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%})", color=INK2)
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%})", color=INK2)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, markerscale=1.6)
    return ratio


def main() -> None:
    """Vẽ hai hình (chuẩn hóa và đặc trưng gốc) cho 4 dataset và in tỉ lệ phương sai."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundles = [load_dataset_from_release(Path("hf_release"), name) for name in DATASETS]
    for standardize, tag, kind in [(True, "std", "đặc trưng chuẩn hóa z-score"), (False, "raw", "đặc trưng gốc")]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
        for ax, bundle in zip(axes.flat, bundles):
            ratio = plot_dataset(ax, bundle, standardize)
            print(tag, bundle.dataset_id, ratio.round(3), "tổng", ratio.sum().round(3))
        fig.suptitle(f"PCA 2D trên {kind}", color=INK, fontsize=13)
        path = OUT_DIR / f"pca_{tag}.png"
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)
        print("Đã lưu:", path)


if __name__ == "__main__":
    main()
