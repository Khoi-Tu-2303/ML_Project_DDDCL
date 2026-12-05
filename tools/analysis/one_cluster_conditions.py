"""Mỗi lớp đúng một cụm Gauss, không lật nhãn: khi nào DDCL Point / Density tương quan với độ khó thật?

Độ khó thật = log p(lớp kia | x) - log p(lớp mình | x) (xếp hạng như 1 - p(y|x), prior bằng nhau, tính chính xác).
Spearman tính trong từng lớp và gộp, trung bình ± std qua 30 tập.

Chạy từ thư mục gốc: python tools/analysis/one_cluster_conditions.py
"""

import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, spearmanr

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class

OUT = Path("outputs/one_cluster_conditions")
I = np.eye(2)
SCENARIOS = {  # tên: (tâm 0, hiệp phương sai 0, tâm 1, hiệp phương sai 1)
    "cạnh nhau, tâm cách 1": ((0, 0), I, (1, 0), I),
    "cạnh nhau, tâm cách 2": ((0, 0), I, (2, 0), I),
    "cạnh nhau, tâm cách 4": ((0, 0), I, (4, 0), I),
    "đồng tâm, lớp 1 rộng hơn": ((0, 0), I, (0, 0), 9 * I),
}


def one_set(params: tuple, n: int, seed: int) -> list[dict]:
    """Sinh một tập n mẫu mỗi lớp; trả về Spearman của point và density theo từng nhóm."""
    m0, c0, m1, c1 = params
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.multivariate_normal(m0, c0, n), rng.multivariate_normal(m1, c1, n)])
    y = np.repeat([0, 1], n)
    log_f = np.stack([multivariate_normal(m0, c0).logpdf(X), multivariate_normal(m1, c1).logpdf(X)], axis=1)
    difficulty = log_f[np.arange(2 * n), 1 - y] - log_f[np.arange(2 * n), y]
    geometry = compute_geometry(X, y)
    part = partition_by_class(geometry.normalized_distances, y, n_levels=6, grid_points=200)
    counts = Counter(part.bin_assignments.tolist())
    scores = {"point": geometry.normalized_distances, "density": np.array([-counts[b] for b in part.bin_assignments])}
    groups = {"lớp 0": y == 0, "lớp 1": y == 1, "gộp": np.ones(2 * n, bool)}
    return [{"score": s, "group": g, "rho": spearmanr(v[m], difficulty[m])[0]}
            for s, v in scores.items() for g, m in groups.items()]


def main() -> None:
    """Chạy mọi kịch bản với n = 50 và 1000 mẫu mỗi lớp."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"scenario": name, "n_per_class": n, "seed": s, **r}
            for name, params in SCENARIOS.items() for n in (50, 1000) for s in range(30)
            for r in one_set(params, n, s)]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "per_seed.csv", index=False, lineterminator="\n")
    agg = table.groupby(["scenario", "n_per_class", "score", "group"], sort=False).rho.agg(["mean", "std"])
    agg.to_csv(OUT / "summary.csv", lineterminator="\n")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
