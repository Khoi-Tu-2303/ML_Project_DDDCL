"""Dữ liệu 2D nhỏ, mỗi nhãn một cụm Gauss, nhiễu cao: so điểm DDCL với độ khó thật tính từ p(y|x).

Vì tham số hai cụm đã biết, p(y|x) tính chính xác (Bayes, prior bằng nhau), kể cả việc lật nhãn tỷ lệ FLIP:
  p(y_quan_sát = 1 | x) = (1 - FLIP) * p1(x) + FLIP * (1 - p1(x)).
Độ khó thật của (x, y) = 1 - p(y | x). Điểm DDCL dựng trên toàn bộ tập với nhãn quan sát (bins 6 / lưới 200,
không SMOTE): point = khoảng cách chuẩn hóa tới tâm lớp; density = - số mẫu trong bin gộp.

Chạy từ thư mục gốc (mặc định là mức nhiễu cao; mức nhiễu thấp truyền tham số):
  python tools/analysis/toy_difficulty_correlation.py
  python tools/analysis/toy_difficulty_correlation.py --flip 0.04 --sep 3.0 --out outputs/toy_difficulty_low
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, multivariate_normal, rankdata, spearmanr

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class

N_PER_CLASS, FLIP, N_REPEATS = 50, 0.20, 30
MEANS = [np.array([-0.8, 0.0]), np.array([0.8, 0.0])]
COVS = [np.array([[1.0, 0.6], [0.6, 1.0]]), np.array([[1.0, -0.3], [-0.3, 0.7]])]
OUT = Path("outputs/toy_difficulty")


def make_data(seed: int) -> pd.DataFrame:
    """Sinh một tập; trả về đặc trưng, nhãn, p(y|x), độ khó thật và hai điểm DDCL."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.multivariate_normal(m, c, N_PER_CLASS) for m, c in zip(MEANS, COVS)])
    y_clean = np.repeat([0, 1], N_PER_CLASS)
    flipped = np.zeros(len(X), dtype=int)
    for c in (0, 1):  # lật đúng tỷ lệ FLIP trong mỗi lớp để hai lớp vẫn cân bằng
        flipped[rng.choice(np.flatnonzero(y_clean == c), round(FLIP * N_PER_CLASS), replace=False)] = 1
    y = y_clean ^ flipped
    f0, f1 = (multivariate_normal(m, c).pdf(X) for m, c in zip(MEANS, COVS))
    p1 = (1 - FLIP) * f1 / (f0 + f1) + FLIP * f0 / (f0 + f1)
    p_y = np.where(y == 1, p1, 1 - p1)

    geometry = compute_geometry(X, y)
    part = partition_by_class(geometry.normalized_distances, y, n_levels=6, grid_points=200)
    counts = Counter(part.bin_assignments.tolist())
    return pd.DataFrame({
        "x1": X[:, 0], "x2": X[:, 1], "y": y, "y_clean": y_clean, "flipped": flipped, "p_y_given_x": p_y,
        "difficulty": 1 - p_y, "point": geometry.normalized_distances,
        "density": [-counts[b] for b in part.bin_assignments],
    })


def correlations(df: pd.DataFrame) -> list[dict]:
    """Spearman và Kendall giữa mỗi điểm DDCL và độ khó thật, trên mọi mẫu, từng lớp và mẫu không bị lật."""
    groups = {"tất cả": df, "lớp 0": df[df.y == 0], "lớp 1": df[df.y == 1],
              "không bị lật": df[df.flipped == 0], "bị lật": df[df.flipped == 1]}
    return [{"score": s, "group": g, "n": len(d), "spearman": spearmanr(d[s], d.difficulty)[0],
             "kendall": kendalltau(d[s], d.difficulty)[0]}
            for s in ("point", "density") for g, d in groups.items()]


def main() -> None:
    """Phân tích tập seed 0 (lưu CSV, hình) rồi lặp lại N_REPEATS tập để đo độ dao động."""
    global FLIP, MEANS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flip", type=float, default=FLIP, help="tỷ lệ nhãn bị lật trong mỗi lớp")
    parser.add_argument("--sep", type=float, default=1.6, help="khoảng cách giữa hai tâm cụm")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    FLIP, OUT = args.flip, args.out
    MEANS = [np.array([-args.sep / 2, 0.0]), np.array([args.sep / 2, 0.0])]
    assert abs(FLIP * N_PER_CLASS - round(FLIP * N_PER_CLASS)) < 1e-9, "flip * N_PER_CLASS phải là số nguyên"
    OUT.mkdir(parents=True, exist_ok=True)
    df = make_data(0)
    ranked = df.assign(rank_true=rankdata(df.difficulty), rank_point=rankdata(df.point),
                       rank_density=rankdata(df.density)).sort_values("difficulty")
    ranked.to_csv(OUT / "toy_seed0.csv", index=False, lineterminator="\n", float_format="%.6f")
    one = pd.DataFrame(correlations(df))
    many = pd.concat([pd.DataFrame(correlations(make_data(s))) for s in range(N_REPEATS)])
    agg = many.groupby(["score", "group"], sort=False)[["spearman", "kendall"]].agg(["mean", "std"])
    one.to_csv(OUT / "correlation_seed0.csv", index=False, lineterminator="\n")
    agg.to_csv(OUT / "correlation_repeats.csv", lineterminator="\n")
    print(one.round(3).to_string(index=False))
    print(agg.round(3).to_string())
    columns = ["x1", "x2", "y", "flipped", "p_y_given_x", "rank_true", "rank_point", "rank_density"]
    print(pd.concat([ranked.head(5), ranked.tail(5)])[columns].round(3).to_string(index=False))
    quint = np.minimum((rankdata(df.point) - 0.5) / len(df) * 5, 4).astype(int)
    print("độ khó TB theo 5 nhóm point:", df.difficulty.groupby(quint).mean().round(3).tolist())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for c, marker, color in ((0, "o", "#2a78d6"), (1, "^", "#eb6834")):
        d = df[df.y == c]
        axes[0, 0].scatter(d.x1, d.x2, c=color, marker=marker, s=34, label=f"nhãn {c}")
    f = df[df.flipped == 1]
    axes[0, 0].scatter(f.x1, f.x2, s=110, facecolors="none", edgecolors="#0b0b0b", lw=1, label="bị lật")
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 0].set_title("Dữ liệu")
    for ax, (column, title) in zip(axes[0, 1:], (("rank_true", "Hạng độ khó thật 1 - p(y|x)"),
                                                 ("rank_point", "Hạng độ khó theo Point"))):
        d = ranked
        for c, marker in ((0, "o"), (1, "^")):
            m = d.y == c
            sc = ax.scatter(d.x1[m], d.x2[m], c=d[column][m], cmap="Blues", vmin=-20, vmax=len(d),
                            marker=marker, s=40, edgecolors="#555555", linewidths=0.4)
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, label="hạng (đậm = khó)")
    for ax, (column, title) in zip(axes[1, :2], (("rank_point", "Point"), ("rank_density", "Density"))):
        for c, marker, color in ((0, "o", "#2a78d6"), (1, "^", "#eb6834")):
            m = ranked.y == c
            ax.scatter(ranked.rank_true[m], ranked[column][m], c=color, marker=marker, s=26)
        rho = spearmanr(ranked.rank_true, ranked[column])[0]
        ax.plot([1, len(ranked)], [1, len(ranked)], color="#8a8a85", ls=":", lw=1.2)
        ax.set_title(f"{title}: Spearman = {rho:.3f}")
        ax.set_xlabel("hạng độ khó thật")
        ax.set_ylabel(f"hạng theo {title}")
    ax = axes[1, 2]
    for s, color, offset in (("point", "#2a78d6", -0.15), ("density", "#eb6834", 0.15)):
        v = many[many.score == s].groupby("group", sort=False).spearman
        pos = np.arange(len(v.mean())) + offset
        ax.errorbar(v.mean(), pos, xerr=v.std(), fmt="o" if s == "point" else "s", color=color, capsize=3,
                    label=s.capitalize())
    ax.set_yticks(np.arange(len(v.mean())), v.mean().index)
    ax.invert_yaxis()
    ax.axvline(0, color="#8a8a85", ls=":", lw=1.2)
    ax.set_title(f"Spearman qua {N_REPEATS} tập sinh lại (TB ± std)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "toy_difficulty.png", dpi=120)


if __name__ == "__main__":
    main()
