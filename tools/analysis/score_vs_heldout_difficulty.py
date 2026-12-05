"""
E2: điểm độ khó DDCL có tương quan với độ khó thực nghiệm trên dữ liệu thật không.

Độ khó tham chiếu của một mẫu: trung bình 1 - p(nhãn đúng) của các mạng No Curriculum trong
`outputs/geometry_score` không huấn luyện trên mẫu đó (mẫu nằm ở validation hoặc test của seed; validation
chỉ để theo dõi, không early stopping, không chọn mô hình).

Điểm của mẫu ngoài train được dựng chỉ từ train của cùng seed, trên đặc trưng thô, bins 6 / lưới 200:
  DDCL Point      khoảng cách chuẩn hóa tới tâm lớp của nhãn thật
  DDCL Density    tỷ lệ mẫu train đứng trước mẫu trong thứ tự học (bin đông trước, trong bin gần tâm trước)
  Hiệu khoảng cách  d(x, c_y)/s_y - min_{k != y} d(x, c_k)/s_k
  Hậu nghiệm KDE    1 - p̂(y|x) từ KDE theo lớp (đặc trưng chuẩn hóa theo train)
Mỗi mẫu lấy trung bình điểm và độ khó qua các seed nó được giữ ngoài, rồi tính Pearson (kèm Spearman)
trên các mẫu, khoảng tin cậy 95% bằng bootstrap trên mẫu.

Dataset được đưa vào kết luận khi balanced accuracy test trung bình của No Curriculum >= 90%; các dataset
còn lại vẫn được tính và báo. Chạy từ thư mục gốc:

    .\\.venv\\Scripts\\python.exe tools/analysis/score_vs_heldout_difficulty.py

Kết quả trong `outputs/score_vs_difficulty_heldout/`: samples.csv, correlation.csv, difference.csv,
quintile.csv, diagnostics.csv. Mỗi dataset được ghi thành một run W&B offline trong `runs/`.
"""

import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, rankdata, spearmanr

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class
from dddcl.curriculum.scoring import create_curriculum
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import get_or_create_split
from dddcl.models.architecture import LayerSpec
from dddcl.models.mlp import create_layerwise_mlp
from dddcl.tracking import ExperimentTracker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from density_difficulty import density_scores  # noqa: E402

RUNS, SUFFIX = Path("outputs/geometry_score"), "geometry_score"
OUT = Path("outputs/score_vs_difficulty_heldout")
DATASETS = ["banknote", "breast_cancer_diagnostic", "cancer", "clean1", "haberman", "liver", "new_thyroid", "pima"]
SEEDS = range(30)
SCORES = ["DDCL Point", "DDCL Density", "Hiệu khoảng cách", "Hậu nghiệm KDE"]
PAIRS = [("Hiệu khoảng cách", "DDCL Point"), ("Hiệu khoảng cách", "DDCL Density"),
         ("Hậu nghiệm KDE", "DDCL Point"), ("Hậu nghiệm KDE", "DDCL Density")]
THRESHOLD, BOOTSTRAP = 0.90, 2000


def predict(run: Path, X: np.ndarray, n_classes: int) -> np.ndarray:
    """
    Xác suất của từng lớp theo checkpoint của một run.

    Tham số:
        run: thư mục run.
        X: đặc trưng đã chuẩn hóa.
        n_classes: số lớp.

    Trả về:
        Mảng (n, n_classes).
    """
    config = json.loads((run / "resolved_config.json").read_text(encoding="utf-8"))
    layers = [LayerSpec(**layer) for layer in config["architecture"]["layers"]]
    model = create_layerwise_mlp(X.shape[1], n_classes, layers)
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32)).double()
    if logits.shape[1] == 1:
        p1 = torch.sigmoid(logits[:, 0])
        return torch.stack([1 - p1, p1], dim=1).numpy()
    return torch.softmax(logits, dim=1).numpy()


def held_out_scores(X_train: np.ndarray, y_train: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    """
    Điểm độ khó của các mẫu (X, y), dựng chỉ từ tập train (cao = khó).

    Tham số:
        X_train, y_train: đặc trưng thô và nhãn train.
        X, y: đặc trưng thô và nhãn của mẫu cần chấm.

    Trả về:
        dict theo `SCORES`.
    """
    geometry = compute_geometry(X_train, y_train)
    part = partition_by_class(geometry.normalized_distances, y_train, n_levels=6, grid_points=200)
    counts = Counter(part.bin_assignments.tolist())
    train_count = np.array([counts[b] for b in part.bin_assignments])
    train_bin, train_dist = part.bin_assignments, geometry.normalized_distances

    def position(bin_index: int, distance: float) -> float:
        """Tỷ lệ mẫu train đứng trước khóa (bin đông trước, hòa thì chỉ số bin nhỏ trước, rồi khoảng cách)."""
        count = counts.get(bin_index, 0)
        before = ((train_count > count) | ((train_count == count) & (train_bin < bin_index))
                  | ((train_bin == bin_index) & (train_dist < distance)))
        return float(before.mean())

    # Kiểm tra: công thức vị trí trùng với thứ tự thật của pipeline trên chính tập train
    ids = [f"r{i:06d}" for i in range(len(y_train))]
    order = create_curriculum("ddcl_density", ids, train_dist, train_bin).ordered_train_ids
    rank = {sample_id: k / len(ids) for k, sample_id in enumerate(order)}
    mismatch = [abs(position(int(train_bin[i]), train_dist[i]) - rank[ids[i]]) for i in range(len(ids))]
    ties = len(ids) - len(set(zip(train_bin.tolist(), train_dist.tolist())))
    assert max(mismatch) <= (ties + 0.5) / len(ids), "vị trí DDCL Density lệch với create_curriculum"

    classes = sorted(geometry.centroids)
    normalized = np.stack([np.linalg.norm(X - geometry.centroids[c], axis=1)
                           / max(geometry.class_norms[c], 1e-12) for c in classes], axis=1)
    column = np.searchsorted(classes, y)
    rows = np.arange(len(y))
    own = normalized[rows, column]
    others = normalized.copy()
    others[rows, column] = np.inf
    density = np.empty(len(y))
    for i, c in enumerate(y):
        bounds = part.boundaries[int(c)]
        local = int(np.clip(np.searchsorted(bounds, own[i], side="right") - 1, 0, len(bounds) - 2))
        density[i] = position(local, own[i])
    log_odds = density_scores(X_train, y_train, X, y)["KDE posterior"]
    return {"DDCL Point": own, "DDCL Density": density, "Hiệu khoảng cách": own - others.min(axis=1),
            "Hậu nghiệm KDE": 1.0 / (1.0 + np.exp(-np.clip(log_odds, -700, 700)))}


def collect(name: str) -> tuple[pd.DataFrame, dict]:
    """
    Chấm mọi mẫu của một dataset qua 30 seed.

    Tham số:
        name: id dataset.

    Trả về:
        (bảng mỗi dòng một mẫu: điểm và độ khó trung bình qua các seed giữ ngoài; dict chẩn đoán thước đo).
    """
    bundle = load_dataset_from_release(Path("hf_release"), name)
    rows, probabilities, balanced = [], [], []
    for seed in SEEDS:
        run = RUNS / f"{name}_no_curriculum_s{seed}_{SUFFIX}"
        assert (run / "status.json").is_file(), f"thiếu run {run}"
        data = prepare_processed_split(bundle, get_or_create_split(bundle, seed))
        ids = list(data.val_ids) + list(data.test_ids)
        assert not set(ids) & set(data.train_ids)
        X_scaled = np.concatenate([data.X_val_scaled, data.X_test_scaled])
        X_raw = np.concatenate([data.X_val_raw, data.X_test_raw]).astype(float)
        y = np.concatenate([data.y_val, data.y_test]).astype(int)
        p = predict(run, X_scaled, bundle.n_classes)
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        n_test = len(data.y_test)
        assert abs((p[-n_test:].argmax(axis=1) == y[-n_test:]).mean() - metrics["test_accuracy"]) < 1e-6, run.name
        balanced.append(metrics["test_balanced_accuracy"])
        scores = held_out_scores(data.X_train_raw.astype(float), data.y_train.astype(int), X_raw, y)
        frame = pd.DataFrame({"id": ids, "seed": seed, "y": y, "difficulty": 1 - p[np.arange(len(y)), y], **scores})
        rows.append(frame)
        probabilities.append(pd.DataFrame(p).assign(id=ids, seed=seed))

    long = pd.concat(rows, ignore_index=True)
    samples = long.groupby("id", sort=True)[["y", "difficulty", *SCORES]].mean()
    samples["y"] = samples.y.astype(int)
    samples["n_held_out"] = long.groupby("id").size()
    mean_p = pd.concat(probabilities).drop(columns="seed").groupby("id", sort=True).mean().loc[samples.index].to_numpy()

    y = samples.y.to_numpy()
    onehot = np.eye(bundle.n_classes)[y]
    prior = np.tile(onehot.mean(axis=0), (len(y), 1))

    def log_loss(q):
        return float(-np.log(np.clip(q[np.arange(len(y)), y], 1e-7, 1)).mean())

    def brier(q):
        return float(((q - onehot) ** 2).sum(axis=1).mean())

    ece = []
    for c in range(bundle.n_classes):
        level = np.minimum((mean_p[:, c] * 10).astype(int), 9)
        ece.append(sum((level == k).mean() * abs(mean_p[level == k, c].mean() - onehot[level == k, c].mean())
                       for k in np.unique(level)))
    first = long[long.seed < 15].groupby("id").difficulty.mean()
    second = long[long.seed >= 15].groupby("id").difficulty.mean()
    both = first.index.intersection(second.index)
    diagnostics = {
        "dataset": name, "n": len(samples), "n_total": len(bundle.frame),
        "held_out_min": int(samples.n_held_out.min()), "held_out_median": float(samples.n_held_out.median()),
        "balanced_accuracy": float(np.mean(balanced)), "included": bool(np.mean(balanced) >= THRESHOLD),
        "log_loss": log_loss(mean_p), "log_loss_prior": log_loss(prior),
        "brier_skill": 1 - brier(mean_p) / brier(prior), "ece": float(np.mean(ece)),
        "split_half_pearson": pearsonr(first[both], second[both])[0],
        "n_hard": int((samples.difficulty > 0.5).sum()),
    }
    return samples.reset_index().assign(dataset=name), diagnostics


def correlations(samples: pd.DataFrame, name: str, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """
    Tương quan giữa từng điểm và độ khó, kèm khoảng tin cậy bootstrap, và chênh lệch theo cặp.

    Tham số:
        samples: bảng mẫu của một dataset.
        name: id dataset.
        seed: seed của bootstrap.

    Trả về:
        (dòng tương quan theo nhóm và điểm; dòng chênh lệch tương quan gộp theo `PAIRS`).
    """
    rng = np.random.default_rng(seed)
    out, differences = [], []
    groups = {"gộp": np.ones(len(samples), bool),
              **{f"lớp {c}": (samples.y == c).to_numpy() for c in sorted(samples.y.unique())}}
    for group, mask in groups.items():
        part = samples[mask]
        h = part.difficulty.to_numpy()
        draws = rng.integers(0, len(part), size=(BOOTSTRAP, len(part)))
        for method, correlate in (("pearson", pearsonr), ("spearman", spearmanr)):
            values, boot = {}, {}
            for score in SCORES:
                x = part[score].to_numpy()
                values[score] = correlate(x, h)[0]
                xs, hs = x[draws], h[draws]
                if method == "spearman":
                    xs, hs = rankdata(xs, axis=1), rankdata(hs, axis=1)
                xs = xs - xs.mean(axis=1, keepdims=True)
                hs = hs - hs.mean(axis=1, keepdims=True)
                boot[score] = (xs * hs).sum(axis=1) / np.sqrt((xs ** 2).sum(axis=1) * (hs ** 2).sum(axis=1))
                low, high = np.nanpercentile(boot[score], [2.5, 97.5])
                out.append({"dataset": name, "group": group, "method": method, "score": score,
                            "n": len(part), "r": values[score], "ci_low": low, "ci_high": high})
            if group == "gộp":
                for other, base in PAIRS:
                    low, high = np.nanpercentile(boot[other] - boot[base], [2.5, 97.5])
                    differences.append({"dataset": name, "method": method, "score": other, "baseline": base,
                                        "difference": values[other] - values[base], "ci_low": low, "ci_high": high})
    return out, differences


def quintiles(samples: pd.DataFrame, name: str) -> list[dict]:
    """Độ khó trung bình của 5 nhóm bằng nhau khi xếp mẫu theo từng điểm từ dễ đến khó."""
    rows = []
    for score in SCORES:
        group = np.minimum((rankdata(samples[score], method="ordinal") - 1) * 5 // len(samples), 4)
        for q in range(5):
            rows.append({"dataset": name, "score": score, "quintile": q + 1,
                         "difficulty": samples.difficulty[group == q].mean(), "n": int((group == q).sum())})
    return rows


def track(name: str, diagnostics: dict, table: list[dict]) -> None:
    """Ghi một dataset thành một run W&B offline."""
    run_id = f"e2_score_difficulty_{name}"
    run_dir = OUT / "runs" / run_id
    tracker = ExperimentTracker(
        run_dir, {"run_id": run_id, "experiment": "score_vs_heldout_difficulty", "dataset_id": name,
                  "source_runs": str(RUNS.as_posix()), "seeds": len(SEEDS), "bootstrap": BOOTSTRAP},
        tags=["empirical", "score_difficulty", "real", name], wandb_name=run_id)
    (run_dir / "trace.jsonl").write_text("", encoding="utf-8")
    for step, record in enumerate(table):
        tracker.log_epoch({"epoch": step, **record})
    summary = {k: v for k, v in diagnostics.items() if k != "dataset"}
    summary.update({f"{r['method']}/{r['score']}": float(r["r"]) for r in table if r["group"] == "gộp"})
    tracker.log_summary(summary)
    tracker.finish()


def main() -> None:
    """Chạy mọi dataset, ghi CSV, ghi W&B offline và in bảng."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    samples, diagnostics, table, differences, fifths = [], [], [], [], []
    for name in DATASETS:
        part, diag = collect(name)
        rows, diff = correlations(part, name)
        track(name, diag, rows)
        samples.append(part)
        diagnostics.append(diag)
        table += rows
        differences += diff
        fifths += quintiles(part, name)
        print("done", name, flush=True)

    frames = {"samples": pd.concat(samples), "diagnostics": pd.DataFrame(diagnostics),
              "correlation": pd.DataFrame(table), "difference": pd.DataFrame(differences),
              "quintile": pd.DataFrame(fifths)}
    for key, frame in frames.items():
        frame.to_csv(OUT / f"{key}.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 220)
    print("\nChẩn đoán thước đo")
    print(frames["diagnostics"].round(3).to_string(index=False))
    pooled = frames["correlation"][frames["correlation"].group == "gộp"]
    for method in ("pearson", "spearman"):
        print(f"\n{method} gộp giữa điểm và độ khó")
        print(pooled[pooled.method == method].pivot(index="dataset", columns="score", values="r")[SCORES]
              .round(3).to_string())
    print("\nPearson trong từng lớp")
    within = frames["correlation"][(frames["correlation"].group != "gộp") & (frames["correlation"].method == "pearson")]
    print(within.pivot(index=["dataset", "group"], columns="score", values="r")[SCORES].round(3).to_string())
    print("\nChênh lệch tương quan gộp (điểm có xét lớp khác trừ DDCL)")
    print(frames["difference"].round(3).to_string(index=False))
    print("\nĐộ khó trung bình theo 5 nhóm điểm (1 = dễ nhất theo điểm)")
    print(frames["quintile"].pivot(index=["dataset", "score"], columns="quintile", values="difficulty")
          .round(3).to_string())


if __name__ == "__main__":
    main()
