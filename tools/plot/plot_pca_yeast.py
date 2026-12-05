"""Chiếu bộ dữ liệu Yeast (UCI id 110) lên 2D bằng PCA.

Dùng:  python tools/plot/plot_pca_yeast.py                  # PCA trên đặc trưng gốc (chỉ trừ trung bình)
       python tools/plot/plot_pca_yeast.py --standardize    # chuẩn hóa z-score trước khi PCA
Đầu vào : tải bằng ucimlrepo (cần mạng; thư viện này không nằm trong requirements.txt).
Đầu ra  : outputs/figures/pca_yeast/pca_yeast_<raw|std>.png và .csv (tọa độ PC1, PC2, nhãn).

Hình gồm một biểu đồ tổng (tô màu 3 lớp đông nhất, còn lại màu xám) và mỗi lớp một ô nhỏ.
PCA không dùng nhãn; nhãn chỉ để tô màu.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "figures" / "pca_yeast"
TOP_COLORS = ["#257de0", "#f47230", "#00b894"]  # tối đa 3 màu còn phân biệt được trên scatter
OTHER, HIGHLIGHT = "#c9c8c4", "#257de0"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def project(features: pd.DataFrame, standardize: bool) -> tuple[pd.DataFrame, PCA]:
    """Chiếu đặc trưng lên 2 thành phần chính.

    Tham số:
        features: bảng đặc trưng số, mỗi dòng một mẫu.
        standardize: True thì chuẩn hóa z-score trước; False thì giữ thang gốc (PCA tự trừ trung bình).
    Trả về:
        (tọa độ với cột PC1, PC2; đối tượng PCA đã fit).
    """
    values = StandardScaler().fit_transform(features) if standardize else features.to_numpy()
    pca = PCA(n_components=2)
    coords = pd.DataFrame(pca.fit_transform(values), columns=["PC1", "PC2"])
    return coords, pca


def style(ax: plt.Axes) -> None:
    """Định dạng trục: lưới mờ, bỏ viền trên và phải."""
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def plot(coords: pd.DataFrame, labels: pd.Series, pca: PCA, standardize: bool, path: Path) -> None:
    """Vẽ biểu đồ tổng và các ô theo từng lớp rồi lưu ra file.

    Tham số:
        coords: tọa độ PC1, PC2.
        labels: nhãn lớp, cùng thứ tự dòng với coords.
        pca: PCA đã fit, dùng để ghi tỉ lệ phương sai.
        standardize: chỉ dùng để ghi chú tiêu đề.
        path: file PNG đầu ra.
    """
    counts = labels.value_counts()
    ratio = pca.explained_variance_ratio_
    xlabel, ylabel = f"PC1 ({ratio[0]:.1%} phương sai)", f"PC2 ({ratio[1]:.1%} phương sai)"

    fig = plt.figure(figsize=(18, 7.4), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.75], wspace=0.03)

    ax = left.subplots()
    top = list(counts.index[: len(TOP_COLORS)])
    rest = ~labels.isin(top)
    ax.scatter(coords.PC1[rest], coords.PC2[rest], s=14, color=OTHER, linewidths=0,
               label=f"{len(counts) - len(top)} lớp còn lại ({rest.sum()})")
    for name, color in zip(top, TOP_COLORS):
        mask = labels == name
        ax.scatter(coords.PC1[mask], coords.PC2[mask], s=14, color=color, alpha=0.7, linewidths=0,
                   label=f"{name} ({counts[name]})")
    style(ax)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, markerscale=1.8)
    kind = "đặc trưng chuẩn hóa z-score" if standardize else "đặc trưng gốc"
    left.suptitle(f"Yeast: PCA 2D trên {kind}\n{len(labels)} mẫu, tổng phương sai giữ lại {ratio.sum():.1%}",
                  color=INK, fontsize=12)

    axes = right.subplots(2, 5, sharex=True, sharey=True)
    for small, name in zip(axes.flat, counts.index):
        mask = labels == name
        small.scatter(coords.PC1[~mask], coords.PC2[~mask], s=6, color=OTHER, linewidths=0)
        small.scatter(coords.PC1[mask], coords.PC2[mask], s=11, color=HIGHLIGHT, alpha=0.8, linewidths=0)
        small.set_title(f"{name}  (n = {counts[name]})", color=INK, fontsize=10)
        style(small)
    for small in axes.flat[len(counts):]:
        small.set_visible(False)
    right.supxlabel("PC1", color=INK2, fontsize=10)
    right.supylabel("PC2", color=INK2, fontsize=10)
    right.suptitle("Từng lớp (xanh) trên nền các lớp khác (xám)", color=INK, fontsize=12)

    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Tải dữ liệu, chạy PCA, in loadings và lưu hình cùng tọa độ."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--standardize", action="store_true", help="chuẩn hóa z-score trước khi PCA")
    args = parser.parse_args()

    yeast = fetch_ucirepo(id=110)
    features = yeast.data.features
    labels = yeast.data.targets.iloc[:, 0].rename("label")

    coords, pca = project(features, args.standardize)
    print("Tỉ lệ phương sai:", pca.explained_variance_ratio_.round(3), "tổng", pca.explained_variance_ratio_.sum().round(3))
    print(pd.DataFrame(pca.components_.T, index=features.columns, columns=["PC1", "PC2"]).round(3))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"pca_yeast_{'std' if args.standardize else 'raw'}"
    pd.concat([coords, labels], axis=1).to_csv(stem.with_suffix(".csv"), index=False)
    plot(coords, labels, pca, args.standardize, stem.with_suffix(".png"))
    print("Đã lưu:", stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
