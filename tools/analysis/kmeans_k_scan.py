"""K-Means với nhiều giá trị k trên 4 dataset (gộp mọi lớp, không dùng nhãn khi phân cụm).

Đặc trưng được chuẩn hóa z-score. Mỗi k được chấm bằng inertia (elbow), silhouette (cao hơn tốt hơn),
Calinski-Harabasz (cao hơn tốt hơn), Davies-Bouldin (thấp hơn tốt hơn); ARI so cụm với nhãn lớp (chỉ để
đối chiếu). Cụm được vẽ trên 2 thành phần chính (PCA chỉ dùng để vẽ).

Chạy từ thư mục gốc: python tools/analysis/kmeans_k_scan.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

from dddcl.data.hf import load_dataset_from_release

DATASETS = ["banknote", "breast_cancer_diagnostic", "haberman", "new_thyroid"]
KS = range(1, 11)
SHOWN_KS = (2, 3, 4, 5, 6)
SEED = 0
OUT = Path("outputs/cluster_analysis/kmeans_k")
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#e34948", "#4a3aa7", "#eb6834"]
MARKERS = ["o", "^", "s", "D", "v", "P"]
SCORES = [("inertia", "Inertia (elbow)"), ("silhouette", "Silhouette ↑"),
          ("calinski_harabasz", "Calinski-Harabasz ↑"), ("davies_bouldin", "Davies-Bouldin ↓")]


def scan(X: np.ndarray, y: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Chạy K-Means cho mọi k trong KS; trả về (bảng điểm, nhãn cụm theo k)."""
    rows, labels = [], {}
    for k in KS:
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        labels[k] = model.labels_
        row = {"k": k, "inertia": model.inertia_,
               "sizes": "/".join(map(str, sorted(np.bincount(model.labels_).tolist(), reverse=True)))}
        if k > 1:
            row.update(silhouette=silhouette_score(X, model.labels_),
                       calinski_harabasz=calinski_harabasz_score(X, model.labels_),
                       davies_bouldin=davies_bouldin_score(X, model.labels_),
                       ari_vs_class=adjusted_rand_score(y, model.labels_))
        rows.append(row)
    return pd.DataFrame(rows), labels


def scatter(ax, P: np.ndarray, groups: np.ndarray, title: str) -> None:
    """Vẽ điểm 2D, mỗi nhóm một màu và một dạng marker."""
    for i, g in enumerate(np.unique(groups)):
        m = groups == g
        ax.scatter(P[m, 0], P[m, 1], s=12, c=COLORS[i], marker=MARKERS[i], linewidths=0, alpha=0.75)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    """Phân tích 4 dataset, ghi bảng điểm CSV và hình."""
    OUT.mkdir(parents=True, exist_ok=True)
    tables = []
    score_fig, score_axes = plt.subplots(len(DATASETS), len(SCORES), figsize=(16, 11))
    for row_axes, name in zip(score_axes, DATASETS):
        bundle = load_dataset_from_release(Path("hf_release"), name)
        X = StandardScaler().fit_transform(bundle.frame[bundle.feature_columns].to_numpy(dtype=float))
        y = bundle.y.to_numpy()
        table, labels = scan(X, y)
        table.insert(0, "dataset", name)
        tables.append(table)
        best = int(table.loc[table.silhouette.idxmax(), "k"])

        for ax, (column, title) in zip(row_axes, SCORES):
            ax.plot(table.k, table[column], color="#2a78d6", lw=1.8, marker="o", ms=5)
            ax.axvline(best, color="#8a8a85", ls=":", lw=1.2)
            ax.set_title(f"{name}: {title}", fontsize=10)
            ax.set_xlabel("k")
            ax.set_xticks(list(KS))
            ax.grid(color="#e5e5e2", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)

        pca = PCA(n_components=2).fit(X)
        P = pca.transform(X)
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
        classes = ", ".join(str(c) for c in np.bincount(y))
        scatter(axes.flat[0], P, y, f"Nhãn lớp thật (cỡ lớp: {classes})")
        for ax, k in zip(axes.flat[1:], SHOWN_KS):
            r = table[table.k == k].iloc[0]
            mark = " (silhouette cao nhất)" if k == best else ""
            scatter(ax, P, labels[k], f"K-Means k={k}: sil={r.silhouette:.3f}{mark}")
        fig.suptitle(f"{name}: n={len(X)}, d={X.shape[1]}, PCA 2D giữ {pca.explained_variance_ratio_.sum():.0%} phương sai")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_clusters.png", dpi=140)
        plt.close(fig)

    score_fig.suptitle("Điểm phân cụm theo k (đường chấm: k có silhouette cao nhất)")
    score_fig.tight_layout(rect=(0, 0, 1, 0.97))
    score_fig.savefig(OUT / "scores.png", dpi=120)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(OUT / "scores.csv", index=False, lineterminator="\n")
    print(result.round(3).to_string(index=False))

    per_class = pd.read_csv("outputs/cluster_analysis/class_clusters.csv")
    per_class = per_class[per_class.dataset.isin(DATASETS)]
    print(per_class[["dataset", "class", "space", "n", "k_sil", "sil", "sizes_at_k_sil", "k_gap",
                     "sil_gauss", "p_gauss"]].to_string(index=False))


if __name__ == "__main__":
    main()
