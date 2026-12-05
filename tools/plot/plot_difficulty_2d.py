"""PCA 2D của 4 bộ dữ liệu: tâm lớp và độ khó của từng mẫu train theo ddcl_point và ddcl_density.

Dùng:  python tools/plot/plot_difficulty_2d.py            # seed 0
       python tools/plot/plot_difficulty_2d.py --seed 3
Đầu vào : như plot_haberman_3d_difficulty.py (hf_release/, config DDCL). Chạy từ thư mục gốc repo.
Đầu ra  : outputs/figures/pca_small/difficulty_2d_<std|raw>_s<seed>.png

Mỗi lớp một màu; alpha tăng theo vị trí học (nhạt = dễ, đậm = khó). Curriculum luôn tính trên đặc
trưng gốc; std/raw chỉ là không gian dùng để chiếu PCA. PCA fit trên mẫu train thật, mẫu SMOTE và
tâm lớp được chiếu theo cùng phép biến đổi. Khoảng cách trên mặt phẳng 2D không phải khoảng cách
mà DDCL dùng (khoảng cách đó tính trong toàn bộ số chiều).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from dddcl.curriculum.geometry import compute_geometry
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import get_or_create_split, resolve_split_spec
from plot_haberman_3d_difficulty import (CLASS_COLORS, CONFIG, INK, INK2, OUT_DIR, STRATEGIES,
                                         add_alpha_key, curriculum_data, difficulty_colors)

DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic"]


def fit_projection(train_X: np.ndarray, standardize: bool):
    """Fit phép chiếu PCA 2D trên mẫu train thật.

    Tham số:
        train_X: đặc trưng gốc của train.
        standardize: True thì chuẩn hóa z-score trước PCA.
    Trả về:
        (hàm chiếu ma trận đặc trưng gốc về 2D, tỉ lệ phương sai của 2 thành phần).
    """
    scaler = StandardScaler().fit(train_X) if standardize else None
    pca = PCA(n_components=2).fit(scaler.transform(train_X) if scaler else train_X)

    def project(X: np.ndarray) -> np.ndarray:
        return pca.transform(scaler.transform(X) if scaler else X)

    return project, pca.explained_variance_ratio_


def plot_panel(ax, data: dict, centroids: dict, project, ratio: np.ndarray, title: str) -> None:
    """Vẽ một ô 2D: mỗi lớp một màu, alpha theo vị trí học, tâm lớp là ngôi sao."""
    coords = project(data["X"])
    colors = np.zeros((len(coords), 4))
    for c in centroids:
        m = data["y"] == c
        colors[m] = difficulty_colors(CLASS_COLORS[c], data["rank"][m])
    # Trộn thứ tự vẽ để không lớp nào luôn đè lên lớp khác
    order = np.random.RandomState(0).permutation(len(coords))
    for synthetic in (False, True):
        idx = order[data["synthetic"][order] == synthetic]
        style = {"marker": "x", "linewidths": 0.9} if synthetic else {"marker": "o", "linewidths": 0}
        ax.scatter(coords[idx, 0], coords[idx, 1], c=colors[idx], s=24, **style)
    for c, mu in centroids.items():
        point = project(mu.reshape(1, -1))[0]
        ax.scatter(*point, marker="*", s=380, color=CLASS_COLORS[c], edgecolors="black",
                   linewidths=1.3, zorder=5)
    ax.set_title(f"{title}  (SMOTE: {int(data['synthetic'].sum())} mẫu)", color=INK, fontsize=11)
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%})", color=INK2)
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%})", color=INK2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


def main() -> None:
    """Vẽ hai hình (std và raw), mỗi hình 4 dataset x 2 chiến lược."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed của split (và SMOTE)")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prepared = []
    for name in DATASETS:
        bundle = load_dataset_from_release(Path("hf_release"), name)
        split = get_or_create_split(bundle, args.seed, resolve_split_spec(config.get("split")),
                                    Path("outputs/splits"))
        processed = prepare_processed_split(bundle, split)
        centroids = compute_geometry(processed.X_train_raw, processed.y_train).centroids
        runs = [curriculum_data(strategy, key, config, processed) for strategy, key in STRATEGIES]
        prepared.append((name, processed, centroids, runs))
        for (strategy, _), data in zip(STRATEGIES, runs):
            y, rank, syn = data["y"], data["rank"], data["synthetic"]
            means = ", ".join(f"lớp {c}: n={np.sum((y == c) & ~syn)}, vị trí TB {rank[(y == c) & ~syn].mean():.2f}"
                              for c in centroids)
            print(f"{name} {strategy}: SMOTE {syn.sum()} | {means}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for standardize, tag, kind in [(True, "std", "đặc trưng chuẩn hóa z-score"), (False, "raw", "đặc trưng gốc")]:
        fig, axes = plt.subplots(len(prepared), 2, figsize=(14, 5.2 * len(prepared)))
        for row, (name, processed, centroids, runs) in zip(axes, prepared):
            project, ratio = fit_projection(processed.X_train_raw, standardize)
            for ax, (strategy, _), data in zip(row, STRATEGIES, runs):
                plot_panel(ax, data, centroids, project, ratio, f"{name}: {strategy}")
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.075, top=0.955, wspace=0.18, hspace=0.3)
        fig.suptitle(f"Độ khó theo DDCL, tập train seed {args.seed}, PCA trên {kind}", color=INK, fontsize=14, y=0.985)
        add_alpha_key(fig, (0.33, 0.022, 0.34, 0.025), 3)
        star = Line2D([], [], marker="*", linestyle="", markersize=15, color="white", markeredgecolor="black")
        cross = Line2D([], [], marker="x", linestyle="", markersize=8, color=INK2)
        fig.legend([star, cross], ["tâm lớp", "mẫu SMOTE"], loc="lower right", frameon=False)
        path = OUT_DIR / f"difficulty_2d_{tag}_s{args.seed}.png"
        fig.savefig(path, dpi=110, facecolor="white")
        plt.close(fig)
        print("Đã lưu:", path)


if __name__ == "__main__":
    main()
