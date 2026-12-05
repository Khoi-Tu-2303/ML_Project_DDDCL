"""Kiểm tra dataset có thỏa giả định của điểm DDCL Point / DDCL Density không (phân tích mô tả, không huấn luyện).

Hai bảng được ghi ra outputs/score_assumptions/:

summary.csv (mỗi dataset một dòng, tính trên tập train, trung bình qua các seed, `bins` 6/200, không SMOTE)
  hard_pct       % mẫu khó: đa số trong 7 láng giềng gần nhất (đặc trưng chuẩn hóa) khác nhãn
  pt_*, den_*    AUC = xác suất mẫu khó bị thứ tự Point / Density xếp sau mẫu dễ (0.5 = ngẫu nhiên);
                 `raw`/`std` là không gian tính tâm lớp, `_in` là AUC trong từng lớp
  nc_raw, nc_std balanced accuracy của phân loại theo tâm lớp gần nhất (trên chính tập train)
  top_var_share  tỉ lệ phương sai (đặc trưng thô) của đặc trưng lớn nhất
  centroid_pct   % mẫu cùng lớp nằm ở vùng đặc hơn tâm lớp (bán kính 5 láng giềng, đặc trưng chuẩn hóa)
  rho_bin_count  Spearman giữa chỉ số bin (gần -> xa tâm) và số mẫu của bin
  pt_min20, den_min20  tỉ lệ lớp thiểu số trong 20% đầu thứ tự chia cho tỉ lệ vốn có của lớp đó

unimodality.csv (mỗi lớp một dòng, toàn bộ dataset, không gian raw và std)
  dip-dist (Kalogeratos & Likas, 2012): mỗi mẫu làm "người quan sát", chạy Hartigan's dip test trên khoảng cách
  từ nó tới các mẫu còn lại cùng lớp. Lớp bị coi là đa đỉnh khi tỉ lệ người quan sát có p < ALPHA vượt
  VIEWER_THRESHOLD. Không bác bỏ KHÔNG chứng minh lớp đơn đỉnh. Cột k_gap, p_gauss lấy từ
  tools/analysis/class_cluster_count.py nếu file kết quả của nó tồn tại.

Cần thư viện `diptest` (ngoài requirements: `pip install diptest`).

Usage (chạy từ gốc repo):
  python tools/analysis/score_assumption_check.py --self-check
  python tools/analysis/score_assumption_check.py
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import diptest
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class
from dddcl.curriculum.scoring import create_curriculum
from dddcl.data.hf import list_dataset_ids, load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import create_split

N_LEVELS, GRID_POINTS = 6, 200
ALPHA = 0.05              # mức ý nghĩa của dip test cho một người quan sát
VIEWER_THRESHOLD = 0.01   # tỉ lệ người quan sát bác bỏ để coi lớp là đa đỉnh
STRATEGIES = {"pt": "ddcl_point", "den": "ddcl_density"}


def dip_dist(X: np.ndarray) -> dict:
    """Dip-dist cho một nhóm điểm.

    Tham số: X (n, d), các mẫu của một lớp.
    Trả về: tỉ lệ người quan sát có p < ALPHA, p-value nhỏ nhất và kết luận `multimodal`.
    """
    distances = cdist(X, X)
    p = np.array([diptest.diptest(np.delete(row, i))[1] for i, row in enumerate(distances)])
    share = float(np.mean(p < ALPHA))
    return {"viewer_share": share, "min_p": float(p.min()), "multimodal": share > VIEWER_THRESHOLD}


def standardize(X: np.ndarray) -> np.ndarray:
    """Z-score theo cột trên chính X (cột hằng giữ giá trị 0)."""
    std = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)


def hard_first_auc(hard: np.ndarray, position: np.ndarray) -> float:
    """AUC của vị trí trong thứ tự học khi dùng để nhận ra mẫu khó; NaN nếu chỉ có một loại mẫu."""
    return roc_auc_score(hard, position) if 0 < hard.sum() < len(hard) else np.nan


def split_diagnostics(bundle, seed: int) -> dict:
    """Các chỉ số của summary.csv trên tập train của một seed."""
    processed = prepare_processed_split(bundle, create_split(bundle, seed))
    raw, std, y = processed.X_train_raw.astype(float), processed.X_train_scaled.astype(float), processed.y_train
    n, classes = len(y), np.unique(y)
    ids = [f"{i:07d}" for i in range(n)]
    minority = min(classes, key=lambda c: (y == c).sum())

    # độ khó tham chiếu, không dùng tâm lớp
    neighbours = NearestNeighbors(n_neighbors=8).fit(std).kneighbors(std, return_distance=False)[:, 1:]
    hard = (y[neighbours] != y[:, None]).mean(axis=1) > 0.5
    variance = raw.var(axis=0)
    out = {"hard_pct": 100 * hard.mean(), "top_var_share": variance.max() / variance.sum()}

    for space, X in (("raw", raw), ("std", std)):
        geometry = compute_geometry(X, y)
        centroids = np.stack([geometry.centroids[int(c)] for c in classes])
        out[f"nc_{space}"] = 100 * balanced_accuracy_score(y, classes[cdist(X, centroids).argmin(axis=1)])
        part = partition_by_class(geometry.normalized_distances, y, n_levels=N_LEVELS, grid_points=GRID_POINTS)
        for key, strategy in STRATEGIES.items():
            order = create_curriculum(
                strategy, ids, geometry.normalized_distances, part.bin_assignments, seed=seed, labels=y
            ).ordered_train_ids
            position = np.empty(n)
            position[[int(i) for i in order]] = np.arange(n) / (n - 1)
            out[f"{key}_{space}"] = hard_first_auc(hard, position)
            within = [(hard_first_auc(hard[y == c], position[y == c]), hard[y == c].sum() * (~hard[y == c]).sum())
                      for c in classes]
            within = [(a, w) for a, w in within if w > 0]
            out[f"{key}_{space}_in"] = (
                np.average([a for a, _ in within], weights=[w for _, w in within]) if within else np.nan
            )
            if space == "raw":
                out[f"{key}_min20"] = np.mean(y[position <= 0.2] == minority) / np.mean(y == minority)
        if space == "raw":
            counts = pd.Series(part.bin_assignments).value_counts().sort_index()
            out["rho_bin_count"] = spearmanr(counts.index, counts.values).correlation if len(counts) > 2 else np.nan

    denser = []
    for c in classes:
        Z = std[y == c]
        if len(Z) < 8:
            continue
        model = NearestNeighbors(n_neighbors=6).fit(Z)
        own = model.kneighbors(Z)[0][:, 5]
        centre = model.kneighbors(Z.mean(axis=0, keepdims=True), n_neighbors=5)[0][0, 4]
        denser.append(np.mean(own < centre))
    out["centroid_pct"] = 100 * np.mean(denser)
    return out


def unimodality_rows(bundle) -> list[dict]:
    """Dip-dist cho từng lớp của dataset, ở không gian raw và std (z-score trên toàn dataset)."""
    raw = bundle.frame[bundle.feature_columns].to_numpy(dtype=np.float64)
    y = bundle.y.to_numpy()
    return [
        {"dataset": bundle.dataset_id, "class": int(c), "space": space, "n": int((y == c).sum()),
         **dip_dist(X[y == c])}
        for space, X in (("raw", raw), ("std", standardize(raw)))
        for c in np.unique(y)
    ]


def self_check() -> None:
    """Dữ liệu tổng hợp: một Gauss không bị bác bỏ; hai cụm đối xứng quanh tâm bị bác bỏ."""
    rng = np.random.default_rng(0)
    one = rng.standard_normal((400, 5))
    two = rng.standard_normal((400, 5))
    two[:, 0] += np.where(np.arange(400) < 200, -6.0, 6.0)
    for name, X, expected in (("mot Gauss", one, False), ("hai cum doi xung", two, True)):
        result = dip_dist(X)
        radius = np.linalg.norm(X - X.mean(axis=0), axis=1)
        p_radius = diptest.diptest(radius)[1]
        print(f"{name:18s} viewer_share={result['viewer_share']:.3f} multimodal={result['multimodal']} "
              f"| dip test tren khoang cach toi tam: p={p_radius:.3f}")
        if result["multimodal"] != expected:
            raise SystemExit(f"self-check failed for {name}")
        if p_radius < ALPHA:
            raise SystemExit(f"self-check: distances to the centroid should look unimodal for {name}")
    print("self-check OK")


def main() -> None:
    """Chạy self-check, hoặc tính hai bảng cho mọi dataset của release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, default=Path("hf_release"))
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("outputs/score_assumptions"))
    parser.add_argument("--clusters", type=Path, default=Path("outputs/cluster_analysis/class_clusters.csv"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    if args.self_check:
        self_check()
        return

    names = list_dataset_ids(args.release_dir, None) if args.dataset == "all" else [args.dataset]
    summary, modes = [], []
    for name in names:
        bundle = load_dataset_from_release(args.release_dir, name)
        mean = pd.DataFrame([split_diagnostics(bundle, s) for s in range(args.seeds)]).mean()
        summary.append({"dataset": name, "n": len(bundle.frame), "d": len(bundle.feature_columns),
                        "classes": bundle.n_classes, **mean.to_dict()})
        modes += unimodality_rows(bundle)
        print(f"done {name}", flush=True)

    summary_table, mode_table = pd.DataFrame(summary), pd.DataFrame(modes)
    if args.clusters.is_file():
        clusters = pd.read_csv(args.clusters)[["dataset", "class", "space", "k_gap", "p_gauss"]]
        mode_table = mode_table.merge(clusters, on=["dataset", "class", "space"], how="left")
    args.out.mkdir(parents=True, exist_ok=True)
    summary_table.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    mode_table.to_csv(args.out / "unimodality.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 250)
    print(summary_table.round(2).to_string(index=False))
    overview = mode_table.groupby(["dataset", "space"], sort=False).agg(
        classes=("class", "size"), multimodal=("multimodal", "sum"), max_share=("viewer_share", "max")
    )
    print(overview.round(3).to_string())
    print(mode_table[~mode_table.dataset.isin(["isolet", "optical_digits"])].round(4).to_string(index=False))
    print(f"\nĐã ghi: {args.out}")


if __name__ == "__main__":
    main()
