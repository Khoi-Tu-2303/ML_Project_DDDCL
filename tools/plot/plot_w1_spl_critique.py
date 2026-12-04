"""Generate poster-grade 300 DPI figures (F1, F2, F3, F4) for W1 SPL Critique."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEAL = "#1B7A7E"
ORANGE = "#C2410C"
BLUE = "#1D4ED8"
SLATE = "#4B5563"
LIGHT_TEAL = "#5FA8AB"
CRIMSON = "#8B2654"

DATASET_LABELS = {
    "pima": "Pima Indians Diabetes",
    "haberman": "Haberman's Survival",
    "banknote": "Banknote",
}


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")


def plot_f1(summary: dict, fig_dir: Path) -> list[Path]:
    """F1: Lambda -> max weight difference (symlog) for B, C, D, and E2-E1."""
    r1 = pd.DataFrame(summary.get("R1", []))
    if r1.empty:
        return []
    saved: list[Path] = []
    for ds, g in r1.groupby("dataset", sort=False):
        ds_label = DATASET_LABELS.get(ds, ds)
        fig, ax = plt.subplots(figsize=(7.6, 4.9), constrained_layout=True)
        xs = np.arange(len(g))
        labels = [str(v) for v in g["lambda_spec"]]

        ax.plot(xs, g["delta_B_A"], "o-", color=TEAL, lw=2.2, ms=7, label="B vs A (đảo thứ tự batch)")
        ax.plot(xs, g["delta_C_A"], "s--", color=BLUE, lw=1.8, ms=6, label="C vs A (xáo thứ tự batch)")
        ax.plot(xs, g["delta_D_A"], "^-", color=ORANGE, lw=2.2, ms=7, label="D vs A (chia lại mẫu vào batch)")
        ax.plot(xs, g["delta_E2_E1"], "D-", color=CRIMSON, lw=2.2, ms=6.5, label="E2 vs E1 (bỏ sort, đảo thứ tự)")

        ax.set_yscale("symlog", linthresh=1e-12)
        ax.axhline(1e-12, color=SLATE, ls=":", lw=1.1, label="Ngưỡng trùng nhau (1e-12)")
        ax.set_xticks(xs, labels)
        ax.set_ylim(-2e-13, 2.0)
        ax.set_xlabel("Ngưỡng λ", fontsize=11)
        ax.set_ylabel("Chênh lệch trọng số lớn nhất (symlog)", fontsize=11)
        _style_ax(ax)

        # Annotate invalid lambda points and exact-zero markers
        for x, (_, row) in zip(xs, g.iterrows()):
            if not row["valid"]:
                ax.axvspan(x - 0.35, x + 0.35, color="#F3F4F6", alpha=0.85, zorder=0)
                ax.text(x, 1e-10, "không hợp lệ\n(|E| = 0)", ha="center", va="bottom", fontsize=8, color=SLATE)
            elif row["delta_B_A"] == 0.0 and row["delta_C_A"] == 0.0:
                ax.text(x, 3.0e-13, "0", ha="center", va="bottom", fontsize=8.5, color=TEAL, fontweight="bold")

        ax.legend(
            frameon=False,
            fontsize=8.5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            columnspacing=1.2,
        )
        fig.suptitle(f"F1 — {ds_label}: Đổi λ không khôi phục thứ tự DDCL", fontsize=12, fontweight="bold")
        out = fig_dir / f"F1_order_invariance_{ds}.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        saved.append(out)
    return saved


def plot_f2(summary: dict, fig_dir: Path) -> Path | None:
    """F2: Label noise rho -> batch acceptance rate on held-out data vs Bayes reference."""
    rows = summary.get("R3_TN3", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)

    rhos = df["rho"].to_numpy() * 100.0
    ax.plot(rhos, df["eval_accept_04_pct"], "o-", color=ORANGE, lw=2.3, ms=6.5, label="Dữ liệu mới (λ = 0.4)")
    ax.plot(rhos, df["bayes_accept_04_pct"], "--", color=ORANGE, lw=1.5, alpha=0.75, label="Lý thuyết Bayes (λ = 0.4)")
    ax.plot(rhos, df["eval_accept_06_pct"], "s-", color=TEAL, lw=2.3, ms=6.5, label="Dữ liệu mới (λ = 0.6)")
    ax.plot(rhos, df["bayes_accept_06_pct"], "--", color=TEAL, lw=1.5, alpha=0.75, label="Lý thuyết Bayes (λ = 0.6)")
    ax.plot(rhos, df["train_accept_06_pct"], "^:", color=SLATE, lw=1.6, ms=5.5, alpha=0.85, label="Tập train (λ = 0.6)")

    ax.axvline(29.0, color=CRIMSON, ls="-.", lw=1.3)
    ax.text(29.7, 74, "ρ = 29%\nH(ρ) > 0.6", fontsize=9, color=CRIMSON, fontweight="bold")

    ax.set_xlabel("Tỉ lệ nhiễu nhãn ρ (%)", fontsize=11)
    ax.set_ylabel("Tỉ lệ batch đạt ngưỡng L_b < λ (%)", fontsize=11)
    ax.set_ylim(-4, 106)
    ax.set_title("F2: Cùng ngưỡng λ, tỉ lệ nhận batch sụt mạnh theo nhiễu nhãn", fontsize=11.5, fontweight="bold")
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    out = fig_dir / "F2_noise_acceptance.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_f3(summary: dict, fig_dir: Path) -> Path | None:
    """F3: Number of classes K -> initial loss vs ln(K), first accepted epoch, and acceptance."""
    rows_a = summary.get("R3_TN4a", [])
    if not rows_a:
        return None
    dfa = pd.DataFrame(rows_a)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), constrained_layout=True)

    xs = np.arange(len(dfa))
    k_labels = [f"K = {int(k)}" for k in dfa["k_classes"]]

    # Left: Initial mean loss vs ln(K) vs lambda_max = 0.6
    ax = axes[0]
    w = 0.35
    ax.bar(xs - w / 2, dfa["ln_K"], width=w, color=LIGHT_TEAL, label="Lý thuyết ln(K)")
    ax.bar(xs + w / 2, dfa["init_mean_batch_loss"], width=w, color=TEAL, label="Loss khởi động đo thực tế")
    ax.axhline(0.6, color=CRIMSON, ls="--", lw=1.5, label="λ_max = 0.6")
    ax.axhline(0.4, color=ORANGE, ls=":", lw=1.5, label="λ_init = 0.4")
    ax.set_xticks(xs, k_labels)
    ax.set_ylim(0, float(dfa["init_mean_batch_loss"].max()) * 1.15)
    ax.set_ylabel("Cross-Entropy loss ban đầu", fontsize=10.5)
    ax.set_title("Loss khởi động phình theo ln(K) > 0.6", fontsize=11, fontweight="bold")
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: First accepted epoch on held-out data (TN4a)
    ax = axes[1]
    fe04 = dfa["first_accept_epoch_eval_04_mean"].to_numpy()
    fe06 = dfa["first_accept_epoch_eval_06_mean"].to_numpy()
    bars1 = ax.bar(xs - w / 2, np.where(fe04 > 0, fe04, 0), width=w, color=ORANGE, label="Epoch đầu có batch < 0.4")
    bars2 = ax.bar(xs + w / 2, np.where(fe06 > 0, fe06, 0), width=w, color=TEAL, label="Epoch đầu có batch < 0.6")
    max_ep = max(float(np.max(np.where(fe04 > 0, fe04, 0))), float(np.max(np.where(fe06 > 0, fe06, 0))), 1.0)
    ax.set_ylim(0, max_ep * 1.24)
    for x, b1, v1, b2, v2 in zip(xs, bars1, fe04, bars2, fe06):
        if v1 <= 0 and v2 <= 0:
            ax.text(x, 0.5, "không đạt\n(40 epoch)", ha="center", va="bottom", fontsize=8.5, color=CRIMSON, fontweight="bold")
        else:
            t1 = f"{v1:.1f}" if v1 > 0 else "không"
            t2 = f"{v2:.1f}" if v2 > 0 else "không"
            ax.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 0.35, t1, ha="center", va="bottom", fontsize=8.5)
            ax.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 0.35, t2, ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs, k_labels)
    ax.set_ylabel("Epoch đầu tiên có batch đạt ngưỡng", fontsize=10.5)
    ax.set_title("Trì hoãn chấp nhận batch tăng theo số lớp K", fontsize=11, fontweight="bold")
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("F3: Ảnh hưởng của số lớp K đến ngưỡng cứng λ", fontsize=12, fontweight="bold")
    out = fig_dir / "F3_num_classes.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_f4(summary: dict, fig_dir: Path) -> Path | None:
    """F4: Paired test accuracy difference vs A (with 95% CI and +-1 pp equivalence band)."""
    rows = summary.get("R2", [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df = df[df["condition"] != "A"].copy()
    if df.empty:
        return None

    datasets = list(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.9 * len(datasets), 4.1), squeeze=False, constrained_layout=True)

    y_lo_all = min(float(df["ci95_low_pp"].min()), -1.15)
    y_hi_all = max(float(df["ci95_high_pp"].max()), 1.15)
    pad = 0.25 * (y_hi_all - y_lo_all)

    for idx, (ax, ds) in enumerate(zip(axes.ravel(), datasets)):
        sub = df[df["dataset"] == ds]
        xs = np.arange(len(sub))
        means = sub["delta_vs_A_mean_pp"].to_numpy()
        yerr_lo = means - sub["ci95_low_pp"].to_numpy()
        yerr_hi = sub["ci95_high_pp"].to_numpy() - means

        ax.axhspan(-1.0, 1.0, color="#E0F2FE", alpha=0.65, label="Biên tương đương ±1 điểm %")
        ax.axhline(0.0, color=SLATE, ls="--", lw=1.2)
        ax.errorbar(xs, means, yerr=[yerr_lo, yerr_hi], fmt="o", color=TEAL, ecolor=CRIMSON, elinewidth=2.0, capsize=5, ms=7)
        ax.set_xticks(xs, [f"{c} - A" for c in sub["condition"]])
        ax.set_ylim(y_lo_all - pad * 0.5, y_hi_all + pad)
        ax.set_ylabel("Chênh accuracy test (điểm %)", fontsize=10.5)
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} (n = 30 seed, KTC 95%)", fontsize=10.5, fontweight="bold")
        _style_ax(ax)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle("F4: Hệ quả hiệu năng khi đổi thành phần batch (D) và bỏ sort (E1, E2)", fontsize=11.5, fontweight="bold")
    out = fig_dir / "F4_tn2_accuracy.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate F1-F4 figures for W1 SPL Critique.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "w1_spl_critique")
    args = ap.parse_args()

    summary = json.loads((args.out_dir / "summary_tables.json").read_text(encoding="utf-8"))
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    created.extend(plot_f1(summary, fig_dir))
    for fn in (plot_f2, plot_f3, plot_f4):
        p = fn(summary, fig_dir)
        if p is not None:
            created.append(p)

    print(f"[+] Generated {len(created)} figure(s) in {fig_dir}:")
    for p in created:
        print(f"    - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
