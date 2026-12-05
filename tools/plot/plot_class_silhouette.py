"""Silhouette theo k cho từng lớp của 4 dataset (đặc trưng thô, như bước tính tâm lớp của DDCL).

Đọc outputs/cluster_analysis/class_clusters.csv do tools/analysis/class_cluster_count.py ghi ra.

Chạy từ thư mục gốc: python tools/plot/plot_class_silhouette.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATASETS = ["banknote", "breast_cancer_diagnostic", "haberman", "new_thyroid"]
KS = range(2, 9)
OUT = "outputs/cluster_analysis/class_silhouette_raw.png"


def main() -> None:
    """Vẽ một biểu đồ cho mỗi (dataset, lớp): hàng là dataset, cột là lớp."""
    table = pd.read_csv("outputs/cluster_analysis/class_clusters.csv")
    table = table[(table.space == "raw") & table.dataset.isin(DATASETS)]
    n_cols = table.groupby("dataset").size().max()
    fig, axes = plt.subplots(len(DATASETS), n_cols, figsize=(4.4 * n_cols, 12), sharey=True, squeeze=False)
    for row_axes, name in zip(axes, DATASETS):
        rows = table[table.dataset == name].sort_values("class")
        for ax, (_, r) in zip(row_axes, rows.iterrows()):
            scores = [r[f"sil_k{k}"] for k in KS]
            best = int(r.k_sil)
            ax.plot(list(KS), scores, color="#2a78d6", lw=2, marker="o", ms=6)
            ax.plot(best, r[f"sil_k{best}"], marker="o", ms=11, mfc="none", mec="#0b0b0b", mew=1.6)
            ax.set_title(f"{name}, lớp {r['class']} (n={r.n})\ncao nhất: k={best}, {r[f'sil_k{best}']:.3f}", fontsize=10)
            ax.set_xlabel("k")
            ax.set_xticks(list(KS))
            ax.tick_params(labelleft=True)
            ax.set_ylabel("Silhouette")
            ax.grid(color="#e5e5e2", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in row_axes[len(rows):]:
            ax.set_visible(False)
    fig.suptitle("K-Means trong từng lớp: silhouette theo k (đặc trưng thô; cao hơn là tách cụm rõ hơn)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=130)
    print(table[["dataset", "class", "n", "k_sil"] + [f"sil_k{k}" for k in KS]].to_string(index=False))


if __name__ == "__main__":
    main()
