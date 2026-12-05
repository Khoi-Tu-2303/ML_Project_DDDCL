"""Chấm độ khó bằng ước lượng mật độ, so với DDCL Point / Density.

Hai cách dùng mật độ theo lớp p̂(x|y), với các bộ ước lượng KDE Gauss (đa chiều) và một Gauss mỗi lớp
(hiệp phương sai Ledoit-Wolf), thêm kNN:
  own        -log p̂(x | y của mẫu): chỉ nhìn lớp của chính nó
  posterior  log tổng prior*p̂(x|lớp khác) - log prior*p̂(x|y): xếp hạng giống 1 - p̂(y|x)
Đặc trưng chuẩn hóa theo train; bandwidth KDE theo quy tắc Scott, không tinh chỉnh.

Hai phép đánh giá:
  toy   dữ liệu 2 cụm Gauss của toy_difficulty_correlation.py, độ khó thật biết trước; ước lượng 10-fold
        (không mẫu nào tự ước lượng mật độ của mình), 30 tập sinh lại, Spearman.
  real  8 dataset: ước lượng trên train, chấm hàng test, AUC nhận ra mẫu mạng No Curriculum đoán sai.

Chạy từ thư mục gốc: python tools/analysis/density_difficulty.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KernelDensity, NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import score_vs_model_difficulty as real  # noqa: E402
import toy_difficulty_correlation as toy  # noqa: E402

from dddcl.data.hf import load_dataset_from_release  # noqa: E402
from dddcl.data.preprocess import prepare_processed_split  # noqa: E402
from dddcl.data.splits import get_or_create_split  # noqa: E402

OUT = Path("outputs/density_difficulty")
ORDER = ["DDCL Point", "DDCL Density", "KDE own", "Gauss own", "KDE posterior", "Gauss posterior", "kNN posterior"]


def class_log_density(kind: str, X_fit: np.ndarray, y_fit: np.ndarray, X: np.ndarray) -> np.ndarray:
    """log(prior_c) và log p̂(x|c) cho mọi lớp; trả về (log mật độ (n, C), log prior (C,))."""
    classes = np.unique(y_fit)
    out = np.empty((len(X), len(classes)))
    for j, c in enumerate(classes):
        Z = X_fit[y_fit == c]
        if kind == "KDE":
            bandwidth = len(Z) ** (-1.0 / (Z.shape[1] + 4))
            out[:, j] = KernelDensity(bandwidth=bandwidth).fit(Z).score_samples(X)
        else:
            cov = LedoitWolf().fit(Z).covariance_ + 1e-6 * np.eye(Z.shape[1])
            out[:, j] = multivariate_normal(Z.mean(axis=0), cov, allow_singular=True).logpdf(X)
    prior = np.array([(y_fit == c).mean() for c in classes])
    return out, np.log(prior)


def density_scores(X_fit: np.ndarray, y_fit: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    """Mọi điểm độ khó dựa trên mật độ cho các hàng (X, y); cao hơn = khó hơn."""
    scaler = StandardScaler().fit(X_fit)
    X_fit, X = scaler.transform(X_fit), scaler.transform(X)
    classes = np.unique(y_fit)
    column = np.searchsorted(classes, y)
    rows = np.arange(len(X))
    out = {}
    for kind in ("KDE", "Gauss"):
        log_density, log_prior = class_log_density(kind, X_fit, y_fit, X)
        out[f"{kind} own"] = -log_density[rows, column]
        joint = log_density + log_prior
        others = joint.copy()
        others[rows, column] = -np.inf
        out[f"{kind} posterior"] = logsumexp(others, axis=1) - joint[rows, column]
    k = max(3, int(round(np.sqrt(len(X_fit)))))
    neighbours = NearestNeighbors(n_neighbors=k).fit(X_fit).kneighbors(X, return_distance=False)
    same = (y_fit[neighbours] == y[:, None]).sum(axis=1)
    out["kNN posterior"] = -(same + 0.5) / (k + 1)
    return out


def run_toy(flip: float, sep: float) -> pd.DataFrame:
    """Spearman với độ khó thật trên 30 tập tổng hợp ở một mức nhiễu."""
    toy.FLIP = flip
    toy.MEANS = [np.array([-sep / 2, 0.0]), np.array([sep / 2, 0.0])]
    rows = []
    for seed in range(30):
        df = toy.make_data(seed)
        X, y = df[["x1", "x2"]].to_numpy(), df.y.to_numpy()
        scores = {"DDCL Point": df.point.to_numpy(), "DDCL Density": df.density.to_numpy(float)}
        for fit, held in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
            for name, value in density_scores(X[fit], y[fit], X[held], y[held]).items():
                scores.setdefault(name, np.empty(len(y)))[held] = value
        rows += [{"seed": seed, "score": n, "value": spearmanr(v, df.difficulty)[0]} for n, v in scores.items()]
    return pd.DataFrame(rows)


def run_real() -> pd.DataFrame:
    """AUC nhận ra mẫu test bị mạng No Curriculum đoán sai, theo dataset và seed."""
    rows = []
    for name in real.DATASETS:
        bundle = load_dataset_from_release(Path("hf_release"), name)
        for seed in real.SEEDS:
            p = prepare_processed_split(bundle, get_or_create_split(bundle, seed))
            y = p.y_test.astype(int)
            _, wrong = real.model_loss(real.RUNS / f"{name}_no_curriculum_s{seed}_diff_stra", p.X_test_scaled, y,
                                       bundle.n_classes)
            if not 0 < wrong.sum() < len(wrong):
                continue
            ddcl = real.ddcl_difficulty(p)
            scores = {"DDCL Point": ddcl["point"], "DDCL Density": ddcl["density"],
                      **density_scores(p.X_train_raw.astype(float), p.y_train.astype(int), p.X_test_raw.astype(float), y)}
            rows += [{"dataset": name, "seed": seed, "score": n, "value": roc_auc_score(wrong, v)}
                     for n, v in scores.items()]
        print("done", name, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    """Chạy cả hai phép đánh giá, ghi CSV và một hình heatmap."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    toys = pd.concat([run_toy(0.20, 1.6).assign(setting="toy: nhiễu cao"),
                      run_toy(0.04, 3.0).assign(setting="toy: nhiễu nhỏ")])
    toy_table = toys.pivot_table(index="score", columns="setting", values="value").loc[ORDER]
    toy_std = toys.groupby(["score", "setting"]).value.std().unstack().loc[ORDER]
    reals = run_real()
    counts = reals[reals.score == ORDER[0]].groupby("dataset").size()
    usable = [d for d in real.DATASETS if counts.get(d, 0) >= 10]
    real_table = reals.pivot_table(index="score", columns="dataset", values="value").loc[ORDER, usable]
    real_table["trung bình"] = real_table.mean(axis=1)
    toys.to_csv(OUT / "toy_per_seed.csv", index=False, lineterminator="\n")
    reals.to_csv(OUT / "real_per_seed.csv", index=False, lineterminator="\n")
    print(toy_table.round(3).to_string())
    print(toy_std.round(3).to_string())
    print(real_table.round(3).T.to_string())
    print("số seed dùng được:", counts.to_dict())

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 3.4]})
    for ax, table, title, centre in ((axes[0], toy_table, "Tổng hợp: Spearman với độ khó thật", 0.0),
                                     (axes[1], real_table, "Dataset thật: AUC nhận ra mẫu mô hình đoán sai", 0.5)):
        values = table.to_numpy()
        span = np.nanmax(np.abs(values - centre))
        ax.imshow(values, cmap="RdBu", vmin=centre - span, vmax=centre + span, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v - centre) > 0.6 * span else "#0b0b0b")
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(table.shape[0]), table.index)
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "density_difficulty.png", dpi=130)


if __name__ == "__main__":
    main()
