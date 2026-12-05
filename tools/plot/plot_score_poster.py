"""
Các hình cho phần poster về điểm độ khó DDCL.

F1  cùng dữ liệu tổng hợp, lớp 1 ở hai vị trí: điểm DDCL không đổi, độ khó đúng đổi
F1a, F1b  F1 tách thành hai hình (trước và sau khi kéo tâm), không tiêu đề, lưới, vạch trục
F2  tương quan giữa điểm DDCL và độ khó đúng theo khoảng cách hai tâm
F3  Pearson giữa điểm và độ khó No Curriculum ngoài mẫu, các dataset đạt ngưỡng
F4  độ khó trung bình theo 5 nhóm mẫu xếp từ dễ đến khó theo từng điểm
F5  Spearman giữa DDCL Point / DDCL Density và độ khó No Curriculum ngoài mẫu

Đầu vào: `outputs/score_invariance_toy/` và `outputs/score_vs_difficulty_heldout/`
(do `tools/analysis/score_invariance_toy.py` và `score_vs_heldout_difficulty.py` ghi).
Chạy từ thư mục gốc:

    .\\.venv\\Scripts\\python.exe tools/plot/plot_score_poster.py

Hình PNG và SVG nằm trong `outputs/poster_score/`.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from score_invariance_toy import SCENARIOS, ddcl_scores, make_set  # noqa: E402

TOY, REAL = Path("outputs/score_invariance_toy"), Path("outputs/score_vs_difficulty_heldout")
OUT = Path("outputs/poster_score")
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
# điểm -> (màu, ký hiệu); màu theo bảng mặc định đã kiểm tra mù màu, ký hiệu là mã hóa thứ hai
SCORES = {"DDCL Point": ("#257de0", "o"), "DDCL Density": ("#f47230", "s"),
          "Hiệu khoảng cách": ("#00b894", "^"), "Hậu nghiệm KDE": ("#6a4ce2", "D")}
GROUPS = {"gộp": (INK, "o"), "lớp 0": ("#257de0", "s"), "lớp 1": ("#f47230", "^")}
DATASETS = ["banknote", "breast_cancer_diagnostic", "cancer", "clean1", "new_thyroid"]
NAMES = {"breast_cancer_diagnostic": "breast cancer\ndiagnostic", "new_thyroid": "new thyroid"}

plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def tidy(ax, axis: str = "y") -> None:
    """Lưới mờ, bỏ viền trên và phải."""
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=5)


def save(figure, name: str) -> None:
    """Lưu PNG 300 dpi (cho khổ A2) và SVG."""
    for suffix in ("png", "svg"):
        figure.savefig(OUT / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def figure_invariance() -> None:
    """F1: tình huống A, hai giá trị delta, tô màu theo hạng điểm DDCL Point và theo độ khó đúng."""
    deltas = (1, 4)
    figure, axes = plt.subplots(2, 2, figsize=(9, 7.4), sharex=True, sharey=True, layout="constrained")
    for column, delta in enumerate(deltas):
        X, y, h = make_set("A", delta, 200, 0)
        rank = (rankdata(ddcl_scores(X, y)["DDCL Point"]) - 1) / (len(y) - 1)
        for row, (value, vmax, label) in enumerate(((rank, 1.0, "Hạng điểm DDCL Point"),
                                                    (h, 1.0, "Độ khó đúng 1 − p(y|x)"))):
            ax = axes[row, column]
            for c, marker in ((0, "o"), (1, "^")):
                mappable = ax.scatter(*X[y == c].T, c=value[y == c], cmap="Blues", vmin=-0.15, vmax=vmax,
                                      marker=marker, s=22, edgecolors="#7a7a7a", linewidths=0.3)
            for centre in (0, delta):
                ax.plot(centre, 0, marker="x", color="#ec4647", markersize=10, markeredgewidth=2.5)
            tidy(ax, "both")
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(f"Khoảng cách hai tâm δ = {delta}", fontsize=12)
            if column == 1:
                bar = figure.colorbar(mappable, ax=axes[row, :], shrink=0.85)
                bar.set_label(f"{label}\n(đậm = khó)", fontsize=11)
                bar.ax.set_ylim(0, 1)
    figure.suptitle("Dời lớp 1: điểm DDCL giữ nguyên, độ khó đúng thay đổi\n○ lớp 0   △ lớp 1   × tâm", fontsize=13)
    save(figure, "F1_invariance")


def figure_invariance_split() -> None:
    """
    F1a, F1b: tách F1 thành hai hình, trước (δ = 1) và sau (δ = 4) khi kéo tâm lớp 1 ra.

    Mỗi hình gồm hạng điểm DDCL Point (trái) và độ khó đúng (phải), ghi cách tính dưới từng khung,
    một thang màu ngang chung ở dưới và chú thích lớp bên phải; không tiêu đề, lưới, vạch trục.
    Hai hình dùng chung giới hạn trục để so trực tiếp.
    """
    deltas = {"F1a_before": 1, "F1b_after": 4}
    data = {name: make_set("A", delta, 200, 0) for name, delta in deltas.items()}
    points = np.vstack([X for X, _, _ in data.values()])
    low, high = points.min(axis=0) - 0.3, points.max(axis=0) + 0.3
    labels = ("Độ khó DDCL\ntính theo khoảng cách tới tâm lớp của mẫu",
              "Độ khó đúng\ntính từ phân phối Gauss")
    for name, delta in deltas.items():
        X, y, h = data[name]
        rank = (rankdata(ddcl_scores(X, y)["DDCL Point"]) - 1) / (len(y) - 1)
        figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        for ax, value, label in zip(axes, (rank, h), labels):
            for c, marker in ((0, "o"), (1, "^")):
                mappable = ax.scatter(*X[y == c].T, c=value[y == c], cmap="Blues", vmin=-0.15, vmax=1.0,
                                      marker=marker, s=22, edgecolors="#7a7a7a", linewidths=0.3)
            ax.plot([0, delta], [0, 0], linestyle="none", marker="x", color="#ec4647", markersize=10,
                    markeredgewidth=2.5)
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xticks=[], yticks=[], aspect="equal")
            ax.spines[:].set_visible(False)
            ax.set_xlabel(label, fontsize=12, labelpad=8)
        bar = figure.colorbar(mappable, ax=axes, orientation="horizontal", shrink=0.6, aspect=35)
        bar.ax.set_xlim(0, 1)
        bar.set_ticks([0, 1], labels=["0\nDễ", "1\nKhó"])
        bar.set_label("Mức độ khó", fontsize=11, labelpad=-14)
        handles = [plt.Line2D([], [], linestyle="none", marker=marker, color=color, markerfacecolor=face,
                              markersize=9, markeredgewidth=width, label=text)
                   for marker, color, face, width, text in (("o", "#7a7a7a", "#6baed6", 1, "lớp 0"),
                                                            ("^", "#7a7a7a", "#6baed6", 1, "lớp 1"),
                                                            ("x", "#ec4647", "#ec4647", 2.5, "tâm lớp"))]
        figure.legend(handles=handles, loc="outside right center", frameon=False)
        save(figure, name)


def figure_toy_correlation() -> None:
    """F2: Pearson theo delta (gộp và từng lớp), kèm Spearman gộp, 1000 mẫu mỗi lớp."""
    table = pd.read_csv(TOY / "summary.csv")
    table = table[table.n_per_class == 1000]
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharey=True, layout="constrained")
    for row, score in enumerate(("DDCL Point", "DDCL Density")):
        for column, (code, (name, *_)) in enumerate(SCENARIOS.items()):
            ax = axes[row, column]
            part = table[(table.scenario == code) & (table.score == score)]
            for group, (color, marker) in GROUPS.items():
                g = part[part.group == group].sort_values("delta")
                ax.errorbar(g.delta, g.pearson, yerr=g.pearson_ci, color=color, marker=marker, markersize=7,
                            linewidth=2, capsize=2, label=f"Pearson, {group}")
            g = part[part.group == "gộp"].sort_values("delta")
            ax.plot(g.delta, g.spearman, color="#8a8a8a", linestyle="--", linewidth=2, label="Spearman, gộp")
            ax.axhline(0, color="#555555", linewidth=1)
            ax.set_ylim(-1.05, 1.05)
            tidy(ax)
            if row == 0:
                ax.set_title(f"{code}. {name}", fontsize=12)
            if column == 0:
                ax.set_ylabel(f"{score}\ntương quan với độ khó đúng")
            if row == 1:
                ax.set_xlabel("Khoảng cách hai tâm δ")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    save(figure, "F2_toy_correlation")


def figure_real_correlation() -> None:
    """F3: dot plot Pearson gộp theo dataset đạt ngưỡng, khoảng tin cậy bootstrap 95%."""
    table = pd.read_csv(REAL / "correlation.csv")
    table = table[(table.group == "gộp") & (table.method == "pearson")]
    figure, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    base = np.arange(len(DATASETS))
    for offset, (score, (color, marker)) in zip((-0.27, -0.09, 0.09, 0.27), SCORES.items()):
        g = table[table.score == score].set_index("dataset").loc[DATASETS]
        ax.errorbar(g.r, base + offset, xerr=[g.r - g.ci_low, g.ci_high - g.r], fmt=marker, color=color,
                    markersize=8, linewidth=1.8, capsize=2, label=score)
    for position in base[:-1]:
        ax.axhline(position + 0.5, color=GRID, linewidth=1)
    ax.axvline(0, color="#555555", linewidth=1)
    labels = [NAMES.get(d, d) + ("*" if d == "banknote" else "") for d in DATASETS]
    ax.set_yticks(base, labels)
    ax.invert_yaxis()
    tidy(ax, "x")
    ax.set_xlabel("Pearson giữa điểm và độ khó No Curriculum ngoài mẫu (KTC 95%)")
    figure.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, fontsize=11)
    figure.supxlabel("* banknote: không mẫu nào có độ khó trên 0,5", fontsize=10, color=MUTED)
    save(figure, "F3_real_correlation")


def figure_quintiles() -> None:
    """F4: độ khó trung bình theo 5 nhóm điểm; bỏ banknote vì độ khó gần 0 ở mọi nhóm."""
    table = pd.read_csv(REAL / "quintile.csv")
    names = [d for d in DATASETS if d != "banknote"]
    figure, axes = plt.subplots(1, len(names), figsize=(13, 4), layout="constrained")
    for ax, dataset in zip(axes, names):
        for score, (color, marker) in SCORES.items():
            g = table[(table.dataset == dataset) & (table.score == score)]
            ax.plot(g.quintile, g.difficulty, color=color, marker=marker, markersize=7, linewidth=2, label=score)
        ax.set_title(NAMES.get(dataset, dataset).replace("\n", " "), fontsize=12)
        ax.set_xticks(range(1, 6), ["1\ndễ", "2", "3", "4", "5\nkhó"])
        ax.set_ylim(bottom=0)
        tidy(ax)
    axes[0].set_ylabel("Độ khó trung bình (1 − p)")
    figure.supxlabel("Nhóm 20% mẫu, xếp theo từng điểm", fontsize=11)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save(figure, "F4_quintiles")


def figure_real_spearman() -> None:
    """F5: Spearman gộp của riêng DDCL Point và DDCL Density, khoảng tin cậy bootstrap 95%."""
    table = pd.read_csv(REAL / "correlation.csv")
    table = table[(table.group == "gộp") & (table.method == "spearman")]
    figure, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    base = np.arange(len(DATASETS))
    for offset, score in zip((-0.14, 0.14), ("DDCL Point", "DDCL Density")):
        color, marker = SCORES[score]
        g = table[table.score == score].set_index("dataset").loc[DATASETS]
        ax.errorbar(g.r, base + offset, xerr=[g.r - g.ci_low, g.ci_high - g.r], fmt=marker, color=color,
                    markersize=9, linewidth=2, capsize=3, label=score)
        for value, high, position in zip(g.r, g.ci_high, base + offset):
            ax.annotate(f"{value:.2f}".replace(".", ",").replace("-", "−"), (high, position), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=10, color=color)
    for position in base[:-1]:
        ax.axhline(position + 0.5, color=GRID, linewidth=1)
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_yticks(base, [NAMES.get(d, d) for d in DATASETS])
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 1.0)
    tidy(ax, "x")
    ax.set_xlabel("Spearman giữa điểm ước lượng độ khó (DDCL)\nvà độ khó phân loại thực tế của mô hình (KTC 95%)")
    figure.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, fontsize=11)
    save(figure, "F5_real_spearman_ddcl")


def main() -> None:
    """Vẽ mọi hình."""
    OUT.mkdir(parents=True, exist_ok=True)
    figure_invariance()
    figure_invariance_split()
    figure_toy_correlation()
    figure_real_correlation()
    figure_quintiles()
    figure_real_spearman()
    print("Đã ghi hình vào", OUT)


if __name__ == "__main__":
    main()
