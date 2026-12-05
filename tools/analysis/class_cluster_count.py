"""
Đếm số cụm bên trong từng lớp của mỗi dataset bằng K-Means (phân tích mô tả, không huấn luyện).

Mỗi (dataset, lớp, không gian đặc trưng) được chấm theo ba tiêu chí:
- silhouette với k = 2..K_MAX (không chấm được k = 1);
- gap statistic (Tibshirani et al., 2001) với k = 1..K_MAX, cho phép kết luận "một cụm";
- đối chứng Gauss: silhouette tốt nhất của dữ liệu thật so với silhouette tốt nhất của các mẫu
  rút từ MỘT phân phối Gauss cùng trung bình và hiệp phương sai (p-value Monte Carlo).

Hai không gian đặc trưng: "raw" (như bước tính tâm lớp của DDCL) và "std" (z-score trên toàn dataset).

Chạy từ thư mục gốc: python tools/analysis/class_cluster_count.py
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score

from dddcl.data.hf import list_dataset_ids, load_dataset_from_release

SEED = 0
K_MAX = 8
N_REF = 20      # số mẫu tham chiếu cho gap statistic
N_NULL = 50     # số mẫu Gauss cho đối chứng
N_INIT = 10


def kmeans_scan(X: np.ndarray, k_max: int) -> tuple[dict, dict, dict]:
    """Chạy K-Means với k = 1..k_max.

    Tham số: X (n, d); k_max là số cụm lớn nhất.
    Trả về: (log inertia theo k, silhouette theo k >= 2, kích thước các cụm theo k).
    """
    log_w, sil, sizes = {}, {}, {}
    for k in range(1, k_max + 1):
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)
        log_w[k] = np.log(max(model.inertia_, 1e-300))
        sizes[k] = sorted(np.bincount(model.labels_, minlength=k).tolist(), reverse=True)
        if k >= 2 and 1 < len(np.unique(model.labels_)) < len(X):
            sil[k] = silhouette_score(X, model.labels_)
    return log_w, sil, sizes


def gap_choice(X: np.ndarray, log_w: dict, rng: np.random.Generator) -> int:
    """Chọn k theo gap statistic và luật 1 sai số chuẩn.

    Mẫu tham chiếu phân phối đều trong hộp bao theo các trục chính của X.
    Trả về: k nhỏ nhất thỏa Gap(k) >= Gap(k+1) - s(k+1), hoặc k_max nếu không có k nào thỏa.
    """
    k_max = max(log_w)
    mean = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    Z = (X - mean) @ vt.T
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    ref = np.zeros((N_REF, k_max))
    for b in range(N_REF):
        R = rng.uniform(lo, hi, size=Z.shape) @ vt + mean
        for k in range(1, k_max + 1):
            inertia = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(R).inertia_
            ref[b, k - 1] = np.log(max(inertia, 1e-300))
    gap = ref.mean(axis=0) - np.array([log_w[k] for k in range(1, k_max + 1)])
    se = ref.std(axis=0) * np.sqrt(1 + 1 / N_REF)
    for k in range(1, k_max):
        if gap[k - 1] >= gap[k] - se[k]:
            return k
    return k_max


def gaussian_null(X: np.ndarray, observed: float, k_max: int, rng: np.random.Generator) -> tuple[float, float]:
    """So silhouette tốt nhất của X với dữ liệu rút từ một phân phối Gauss duy nhất.

    Trả về: (silhouette trung bình của đối chứng, p-value Monte Carlo một phía).
    """
    mean = X.mean(axis=0)
    _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
    scale = s / np.sqrt(len(X) - 1)
    best = []
    for _ in range(N_NULL):
        G = (rng.standard_normal((len(X), len(s))) * scale) @ vt + mean
        scores = []
        for k in range(2, k_max + 1):
            labels = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit_predict(G)
            scores.append(silhouette_score(G, labels))
        best.append(max(scores))
    p = (1 + sum(v >= observed for v in best)) / (1 + N_NULL)
    return float(np.mean(best)), float(p)


def analyze_class(dataset: str, label: int, space: str, X: np.ndarray) -> dict:
    """Phân tích một lớp trong một không gian đặc trưng và trả về một dòng kết quả."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    rng = np.random.default_rng(SEED)
    k_max = min(K_MAX, len(np.unique(X, axis=0)) - 1)
    log_w, sil, sizes = kmeans_scan(X, k_max)
    k_sil = max(sil, key=sil.get)
    null_mean, p = gaussian_null(X, sil[k_sil], k_max, rng)
    row = {
        "dataset": dataset,
        "class": label,
        "space": space,
        "n": len(X),
        "d": X.shape[1],
        "k_sil": k_sil,
        "sil": round(sil[k_sil], 3),
        "sizes_at_k_sil": "/".join(map(str, sizes[k_sil])),
        "k_gap": gap_choice(X, log_w, rng),
        "sil_gauss": round(null_mean, 3),
        "p_gauss": round(p, 3),
    }
    row.update({f"sil_k{k}": round(sil[k], 3) if k in sil else np.nan for k in range(2, K_MAX + 1)})
    return row


def main() -> None:
    """Nạp mọi dataset từ hf_release/, phân tích từng lớp và ghi CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", default="hf_release")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--out", default="outputs/cluster_analysis/class_clusters.csv")
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()

    release = Path(args.release_dir)
    ids = list_dataset_ids(release, None) if args.dataset == "all" else [args.dataset]
    tasks = []
    for dataset in ids:
        bundle = load_dataset_from_release(release, dataset)
        raw = bundle.frame[bundle.feature_columns].to_numpy(dtype=np.float64)
        std = raw.std(axis=0)
        scaled = (raw - raw.mean(axis=0)) / np.where(std > 0, std, 1.0)
        y = bundle.y.to_numpy()
        for space, X in (("raw", raw), ("std", scaled)):
            for label in np.unique(y):
                tasks.append(delayed(analyze_class)(dataset, int(label), space, X[y == label]))

    table = pd.DataFrame(Parallel(n_jobs=args.jobs)(tasks))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")
    columns = ["dataset", "class", "space", "n", "d", "k_sil", "sil", "sizes_at_k_sil",
               "k_gap", "sil_gauss", "p_gauss"]
    print(table[columns].to_string(index=False))
    print(f"\nĐã ghi: {out}")


if __name__ == "__main__":
    main()
