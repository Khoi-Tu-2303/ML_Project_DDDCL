"""
E1: điểm độ khó DDCL có tương quan với độ khó đúng không, trên dữ liệu Gauss biết trước p(y|x).

Hai lớp 2 chiều, bằng nhau, không lật nhãn. Lớp 0 đứng tại (0, 0), lớp 1 tại (delta, 0); với cùng seed,
đổi delta chỉ tịnh tiến lớp 1. Độ khó đúng h = 1 - p(y|x) tính từ tham số Gauss thật. Điểm DDCL dựng
trên chính tập vừa sinh đúng như pipeline (bins 6 / lưới 200, SMOTE tắt):
  point    khoảng cách chuẩn hóa tới tâm lớp
  density  vị trí trong thứ tự học của `ddcl_density` (bin đông trước, trong bin gần tâm trước)

Phần "kiểm tra thước đo": huấn luyện mạng 64-32 30 lần trên tập con 70% (phân tầng), lấy 1 - p(y|x) trung
bình trên các lần mẫu bị giữ ngoài và so với h. Đây là cách ước lượng độ khó dùng cho dữ liệu thật.

Chạy từ thư mục gốc:

    .\\.venv\\Scripts\\python.exe tools/analysis/score_invariance_toy.py

Kết quả trong `outputs/score_invariance_toy/`: per_seed.csv, summary.csv, measure_check_per_seed.csv,
measure_check.csv. Mỗi tình huống được ghi thành một run W&B offline trong `runs/`.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import multivariate_normal, pearsonr, spearmanr, t

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class
from dddcl.curriculum.scoring import create_curriculum
from dddcl.models.mlp import create_mlp_model
from dddcl.tracking import ExperimentTracker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_difficulty_correlation as toy  # noqa: E402

OUT = Path("outputs/score_invariance_toy")
I = np.eye(2)
SCENARIOS = {  # mã: (tên, hiệp phương sai lớp 0, hiệp phương sai lớp 1, các delta)
    "A": ("tròn, bằng nhau", I, I, (0.5, 1, 2, 3, 4, 6)),
    "B": ("elip, khác nhau", toy.COVS[0], toy.COVS[1], (0.5, 1, 1.6, 2, 3, 4, 6)),
    "C": ("khác độ rộng", I, 9 * I, (0, 0.5, 1, 2, 3, 4, 6)),
}
SIZES = (50, 1000)
SEEDS = range(30)
CHECK = [("A", 1), ("A", 2), ("A", 4), ("C", 0)]
CHECK_SEEDS, CHECK_REPEATS, CHECK_FRACTION, EPOCHS = range(5), 30, 0.7, 200
GROUPS = ("gộp", "lớp 0", "lớp 1")


def make_set(code: str, delta: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sinh một tập dữ liệu.

    Tham số:
        code: mã tình huống trong `SCENARIOS`.
        delta: khoảng cách giữa hai tâm.
        n: số mẫu mỗi lớp.
        seed: seed; cùng (code, n, seed) cho cùng bộ nhiễu chuẩn ở mọi delta.

    Trả về:
        (X, y, h) với h = 1 - p(y|x) tính từ tham số thật.
    """
    _, cov0, cov1, _ = SCENARIOS[code]
    rng = np.random.default_rng(seed)
    z0, z1 = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    mean1 = np.array([float(delta), 0.0])
    X = np.vstack([z0 @ np.linalg.cholesky(cov0).T, mean1 + z1 @ np.linalg.cholesky(cov1).T])
    y = np.repeat([0, 1], n)
    log_f = np.stack([multivariate_normal((0, 0), cov0).logpdf(X), multivariate_normal(mean1, cov1).logpdf(X)], axis=1)
    rows = np.arange(2 * n)
    h = 1.0 / (1.0 + np.exp(np.clip(log_f[rows, y] - log_f[rows, 1 - y], -700, 700)))
    return X, y, h


def ddcl_scores(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Độ khó theo DDCL của mọi mẫu (cao = khó).

    Tham số:
        X, y: đặc trưng thô và nhãn.

    Trả về:
        dict `DDCL Point` (khoảng cách chuẩn hóa) và `DDCL Density` (vị trí trong thứ tự học, 0 = đầu tiên).
    """
    geometry = compute_geometry(X, y)
    part = partition_by_class(geometry.normalized_distances, y, n_levels=6, grid_points=200)
    ids = [f"r{i:05d}" for i in range(len(y))]
    order = create_curriculum("ddcl_density", ids, geometry.normalized_distances, part.bin_assignments).ordered_train_ids
    position = {sample_id: k for k, sample_id in enumerate(order)}
    return {"DDCL Point": geometry.normalized_distances,
            "DDCL Density": np.array([position[i] for i in ids], dtype=float)}


def correlate(score: np.ndarray, h: np.ndarray, y: np.ndarray) -> list[dict]:
    """Pearson và Spearman giữa điểm và độ khó đúng, gộp và trong từng lớp."""
    masks = {"gộp": np.ones(len(y), bool), "lớp 0": y == 0, "lớp 1": y == 1}
    return [{"group": g, "pearson": pearsonr(score[m], h[m])[0], "spearman": spearmanr(score[m], h[m])[0]}
            for g, m in masks.items()]


def run_scores() -> pd.DataFrame:
    """
    Tính tương quan trên mọi (tình huống, delta, n, seed).

    Kèm kiểm tra bất biến: với cùng seed, điểm DDCL phải trùng nhau ở mọi delta.

    Trả về:
        DataFrame, mỗi dòng một (tình huống, delta, n, seed, điểm, nhóm).
    """
    rows = []
    for code, (_, _, _, deltas) in SCENARIOS.items():
        for n in SIZES:
            for seed in SEEDS:
                reference = None
                for delta in deltas:
                    X, y, h = make_set(code, delta, n, seed)
                    scores = ddcl_scores(X, y)
                    if reference is None:
                        reference = scores
                    assert np.allclose(scores["DDCL Point"], reference["DDCL Point"], rtol=0, atol=1e-9)
                    assert np.array_equal(scores["DDCL Density"], reference["DDCL Density"])
                    rows += [{"scenario": code, "delta": delta, "n_per_class": n, "seed": seed, "score": name, **r}
                             for name, value in scores.items() for r in correlate(value, h, y)]
        print("scores", code, "done", flush=True)
    return pd.DataFrame(rows)


def check_job(job: tuple) -> dict:
    """
    Một lần huấn luyện trên tập con của phần kiểm tra thước đo.

    Tham số:
        job: (mã tình huống, delta, n, seed dữ liệu, số thứ tự lần lấy tập con).

    Trả về:
        dict gồm job, chỉ số mẫu bị giữ ngoài và 1 - p(y|x) của chúng.
    """
    code, delta, n, seed, repeat = job
    X, y, _ = make_set(code, delta, n, seed)
    rng = np.random.default_rng([seed, repeat])
    train = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:int(CHECK_FRACTION * n)] for c in (0, 1)])
    held = np.setdiff1d(np.arange(2 * n), train)
    mean, std = X[train].mean(axis=0), X[train].std(axis=0)
    inputs = torch.tensor((X - mean) / std, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(repeat)
    model = create_mlp_model(input_dim=2, num_classes=2, hidden_dims=(64, 32), dropout_rate=0.0, seed=repeat)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    for _ in range(EPOCHS):
        current = rng.permutation(train)
        for start in range(0, len(current), 32):
            batch = torch.as_tensor(current[start:start + 32].copy())
            optimizer.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(inputs[batch]).reshape(-1),
                                                                 targets[batch]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        p1 = torch.sigmoid(model(inputs[held]).reshape(-1)).numpy()
    return {"job": job, "held": held, "difficulty": np.abs(y[held] - p1)}


def run_check(workers: int = 8) -> pd.DataFrame:
    """
    So độ khó ước lượng bằng mạng (ngoài mẫu) với độ khó đúng.

    Trả về:
        DataFrame, mỗi dòng một (tình huống, delta, n, seed dữ liệu).
    """
    jobs = [(c, d, n, s, r) for c, d in CHECK for n in SIZES for s in CHECK_SEEDS for r in range(CHECK_REPEATS)]
    total, count = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i, out in enumerate(pool.map(check_job, jobs, chunksize=1), 1):
            key = out["job"][:4]
            if key not in total:
                total[key], count[key] = np.zeros(2 * key[2]), np.zeros(2 * key[2])
            total[key][out["held"]] += out["difficulty"]
            count[key][out["held"]] += 1
            if i % 200 == 0:
                print(f"check [{i}/{len(jobs)}]", flush=True)
    rows = []
    for (code, delta, n, seed), summed in total.items():
        _, _, h = make_set(code, delta, n, seed)
        seen = count[(code, delta, n, seed)] > 0
        estimate = summed[seen] / count[(code, delta, n, seed)][seen]
        rows.append({"scenario": code, "delta": delta, "n_per_class": n, "seed": seed,
                     "pearson": pearsonr(estimate, h[seen])[0], "spearman": spearmanr(estimate, h[seen])[0],
                     "mean_abs_error": np.abs(estimate - h[seen]).mean(), "share_held_out": seen.mean()})
    return pd.DataFrame(rows)


def mean_ci(table: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """
    Trung bình qua seed và khoảng tin cậy 95% (phân phối t).

    Tham số:
        table: bảng theo seed.
        keys: cột nhóm.
        columns: cột cần tổng hợp.

    Trả về:
        DataFrame có `<cột>`, `<cột>_ci` (nửa độ rộng) và `n_seeds`.
    """
    rows = []
    for key, g in table.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["n_seeds"] = len(g)
        for column in columns:
            row[column] = g[column].mean()
            row[f"{column}_ci"] = t.ppf(0.975, len(g) - 1) * g[column].std() / np.sqrt(len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def track(summary: pd.DataFrame, check: pd.DataFrame) -> None:
    """Ghi mỗi tình huống thành một run W&B offline."""
    for code, (name, cov0, cov1, deltas) in SCENARIOS.items():
        run_id = f"e1_score_invariance_{code}"
        tracker = ExperimentTracker(
            OUT / "runs" / run_id,
            {"run_id": run_id, "experiment": "score_invariance_toy", "scenario": code, "scenario_name": name,
             "cov0": np.asarray(cov0).tolist(), "cov1": np.asarray(cov1).tolist(), "deltas": list(deltas),
             "sizes": list(SIZES), "seeds": len(SEEDS)},
            tags=["empirical", "score_difficulty", "synthetic"], wandb_name=run_id)
        (OUT / "runs" / run_id / "trace.jsonl").write_text("", encoding="utf-8")
        records = [("score", r) for r in summary[summary.scenario == code].to_dict("records")]
        records += [("measure_check", r) for r in check[check.scenario == code].to_dict("records")]
        for step, (kind, record) in enumerate(records):
            tracker.log_epoch({"epoch": step, "kind": kind, **record})
        pooled = summary[(summary.scenario == code) & (summary.group == "gộp")]
        tracker.log_summary({f"pearson/{r.score}/n{r.n_per_class}/delta{r.delta}": r.pearson
                             for r in pooled.itertuples()})
        tracker.finish()


def main() -> None:
    """Chạy cả hai phần, ghi CSV, ghi W&B offline và in bảng."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed = run_scores()
    summary = mean_ci(per_seed, ["scenario", "n_per_class", "delta", "score", "group"], ["pearson", "spearman"])
    per_seed.to_csv(OUT / "per_seed.csv", index=False, lineterminator="\n")
    summary.to_csv(OUT / "summary.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    for column in ("pearson", "spearman"):
        print(f"\n{column} giữa điểm DDCL và h (trung bình 30 seed)")
        print(summary.pivot_table(index=["scenario", "score", "n_per_class", "group"], columns="delta",
                                  values=column).round(2).to_string(na_rep=""))

    check_rows = run_check()
    check = mean_ci(check_rows, ["scenario", "delta", "n_per_class"], ["pearson", "spearman", "mean_abs_error"])
    check_rows.to_csv(OUT / "measure_check_per_seed.csv", index=False, lineterminator="\n")
    check.to_csv(OUT / "measure_check.csv", index=False, lineterminator="\n")
    print("\nKiểm tra thước đo: 1 - p ngoài mẫu của mạng so với h")
    print(check.round(3).to_string(index=False))
    track(summary, check)


if __name__ == "__main__":
    main()
