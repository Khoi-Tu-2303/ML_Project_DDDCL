"""Tương quan giữa độ khó theo DDCL Point / DDCL Density và độ khó đo bằng dự đoán của mô hình.

Độ khó tham chiếu: mạng No Curriculum đã huấn luyện (checkpoint trong outputs/empirical_different_strategies,
chỉ đọc), chấm trên các hàng TEST của từng seed, nên là đánh giá ngoài mẫu: loss = -log p(nhãn đúng), và đoán sai.
Điểm DDCL của hàng test được tính chỉ từ train của cùng seed, trên đặc trưng thô, bins 6 / lưới 200:
  point    khoảng cách chuẩn hóa tới tâm lớp của nhãn thật (xa = khó)
  density  - số mẫu train trong bin (gộp theo chỉ số bin giữa các lớp) mà hàng rơi vào (bin thưa = khó)
Mỗi seed: Spearman(điểm, loss) gộp và trong từng lớp (trung bình theo cỡ lớp), AUC(điểm -> đoán sai).

Chạy từ thư mục gốc: python tools/analysis/score_vs_model_difficulty.py
"""

import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr, t
from sklearn.metrics import roc_auc_score

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import get_or_create_split
from dddcl.models.architecture import LayerSpec
from dddcl.models.mlp import create_layerwise_mlp

RUNS = Path("outputs/empirical_different_strategies")
OUT = Path("outputs/score_vs_difficulty")
DATASETS = ["banknote", "breast_cancer_diagnostic", "cancer", "clean1", "haberman", "liver", "new_thyroid", "pima"]
SCORES = {"point": ("Point", "#2a78d6"), "density": ("Density", "#eb6834")}
SEEDS = range(30)


def model_loss(run: Path, X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nạp checkpoint của run; trả về (loss từng mẫu, 1 nếu đoán sai)."""
    config = json.loads((run / "resolved_config.json").read_text(encoding="utf-8"))
    layers = [LayerSpec(**layer) for layer in config["architecture"]["layers"]]
    model = create_layerwise_mlp(X.shape[1], n_classes, layers)
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32)).double()
    target = torch.tensor(y)
    if logits.shape[1] == 1:
        z = logits[:, 0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, target.double(), reduction="none")
        pred = (z >= 0).long()
    else:
        loss = torch.nn.functional.cross_entropy(logits, target.long(), reduction="none")
        pred = logits.argmax(dim=1)
    return loss.numpy(), (pred != target).numpy().astype(int)


def ddcl_difficulty(processed) -> dict:
    """Độ khó point và density của các hàng test, dựng hoàn toàn từ tập train."""
    X, y = processed.X_train_raw.astype(float), processed.y_train
    geometry = compute_geometry(X, y)
    part = partition_by_class(geometry.normalized_distances, y, n_levels=6, grid_points=200)
    counts = Counter(part.bin_assignments.tolist())
    X_test, y_test = processed.X_test_raw.astype(float), processed.y_test
    point, density = np.empty(len(y_test)), np.empty(len(y_test))
    for i, (x, c) in enumerate(zip(X_test, y_test)):
        c = int(c)
        norm = geometry.class_norms[c]
        point[i] = np.linalg.norm(x - geometry.centroids[c]) / norm if norm > 1e-12 else 0.0
        bounds = part.boundaries[c]
        local = int(np.clip(np.searchsorted(bounds, point[i], side="right") - 1, 0, len(bounds) - 2))
        density[i] = -counts[local]
    return {"point": point, "density": density}


def rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman; NaN nếu một biến là hằng hoặc ít hơn 3 mẫu."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def main() -> None:
    """Chấm mọi (dataset, seed), ghi CSV và hai hình."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    for name in DATASETS:
        bundle = load_dataset_from_release(Path("hf_release"), name)
        for seed in SEEDS:
            run = RUNS / f"{name}_no_curriculum_s{seed}_diff_stra"
            processed = prepare_processed_split(bundle, get_or_create_split(bundle, seed))
            y = processed.y_test.astype(int)
            loss, wrong = model_loss(run, processed.X_test_scaled, y, bundle.n_classes)
            saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test_accuracy"]
            assert abs((1 - wrong.mean()) - saved) < 1e-6, f"{run.name}: checkpoint does not reproduce test accuracy"
            for key, score in ddcl_difficulty(processed).items():
                within = [(rho(score[y == c], loss[y == c]), (y == c).sum()) for c in np.unique(y)]
                within = [(r, w) for r, w in within if not np.isnan(r)]
                auc = roc_auc_score(wrong, score) if 0 < wrong.sum() < len(wrong) else np.nan
                rows.append({"dataset": name, "seed": seed, "score": key, "rho": rho(score, loss),
                             "rho_within": np.average([r for r, _ in within], weights=[w for _, w in within])
                             if within else np.nan, "auc_wrong": auc, "error_rate": wrong.mean()})
                quint = np.minimum((rankdata(score) - 0.5) / len(score) * 5, 4).astype(int)
                samples.append(pd.DataFrame({"dataset": name, "score": key, "quintile": quint + 1, "wrong": wrong}))
        print("done", name, flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_seed.csv", index=False, lineterminator="\n")
    summary = []
    for (name, key), g in per_seed.groupby(["dataset", "score"], sort=False):
        row = {"dataset": name, "score": key, "error_rate": g.error_rate.mean()}
        for column in ("rho", "rho_within", "auc_wrong"):
            v = g[column].dropna()
            row[column], row[f"{column}_n"] = v.mean(), len(v)
            row[f"{column}_ci"] = t.ppf(0.975, len(v) - 1) * v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False, lineterminator="\n")
    print(summary.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    panels = [("rho", "Spearman(điểm, loss), gộp lớp", 0.0), ("rho_within", "Spearman trong từng lớp", 0.0),
              ("auc_wrong", "AUC nhận ra mẫu đoán sai", 0.5)]
    base = np.arange(len(DATASETS))
    for ax, (column, title, ref) in zip(axes, panels):
        for offset, (key, (label, color)) in zip((-0.15, 0.15), SCORES.items()):
            g = summary[summary.score == key].set_index("dataset").loc[DATASETS].copy()
            g.loc[g[f"{column}_n"] < 10, column] = np.nan  # quá ít seed tính được: không vẽ
            ax.errorbar(g[column], base + offset, xerr=g[f"{column}_ci"], fmt="o" if key == "point" else "s",
                        color=color, ms=7, capsize=3, label=label)
        ax.axvline(ref, color="#8a8a85", ls=":", lw=1.4)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", color="#e5e5e2", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(base, DATASETS)
    axes[0].invert_yaxis()
    fig.suptitle("Độ khó DDCL so với độ khó theo mô hình No Curriculum (test, trung bình 30 seed, KTC 95%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "correlation.png", dpi=130)

    pooled = pd.concat(samples).groupby(["dataset", "score", "quintile"]).wrong.mean() * 100
    pooled.round(2).to_csv(OUT / "error_by_quintile.csv", lineterminator="\n")
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, name in zip(axes.flat, DATASETS):
        for key, (label, color) in SCORES.items():
            s = pooled.loc[name, key]
            ax.plot(s.index, s.values, marker="o" if key == "point" else "s", color=color, lw=2, label=label)
        ax.set_title(name, fontsize=11)
        ax.set_xticks(range(1, 6), ["1\ndễ", "2", "3", "4", "5\nkhó"])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("% đoán sai")
        ax.grid(color="#e5e5e2", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Tỷ lệ mô hình đoán sai theo nhóm 20% độ khó DDCL (điểm tốt thì đường phải đi lên)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "error_by_quintile.png", dpi=130)
    print(pooled.unstack().round(1).to_string())


if __name__ == "__main__":
    main()
