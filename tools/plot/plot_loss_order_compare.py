"""Train loss của No curriculum vs DDCL density vs DDCL point, mỗi dataset 2 biểu đồ: Shuffle | Class Block,
kèm khung phóng to (inset) như tools/plot/plot_error_loss.py.

Dùng:  python tools/plot/plot_loss_order_compare.py            # tất cả dataset
       python tools/plot/plot_loss_order_compare.py haberman pima
       python tools/plot/plot_loss_order_compare.py --log --zoom 50 200      # trục log, zoom epoch 50-200
       python tools/plot/plot_loss_order_compare.py --loss val_loss --no-band --no-inset
Đầu vào : outputs/single_model/<dataset>_<strategy>_s<seed>/trace.jsonl            (Shuffle)
          outputs/runs_final_class_blocks/<dataset>_<strategy>_s<seed>/trace.jsonl  (Class Block)
Đầu ra  : outputs/figures/loss_order/<dataset>_<loss>_shuffle_vs_class_block[_log].png
Đường = mean qua seed, dải = ±1 std. Hai biểu đồ dùng chung trục y (và chung khoảng y của khung zoom)
để so sánh trực tiếp ảnh hưởng của thứ tự dữ liệu. Trục y chính được nới phía trên để khung zoom không đè đường cong.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
SOURCES = [("Shuffle", OUTPUTS / "single_model"), ("Class Block", OUTPUTS / "runs_final_class_blocks")]
STRATEGIES = [  # màu trùng plot_training_curves.py
    ("no_curriculum", "No curriculum", "#2a78d6"),
    ("ddcl_density", "DDCL density", "#eda100"),
    ("ddcl_point", "DDCL point", "#1baf7a"),
]
DATASETS = ["banknote", "breast_cancer_diagnostic", "cancer", "clean1", "haberman", "isolet",
            "liver", "new_thyroid", "optical_digits", "pima"]
PRETTY = {"breast_cancer_diagnostic": "Breast Cancer (D)", "new_thyroid": "New-Thyroid", "optical_digits": "Optical Digits",
          "isolet": "ISOLET", "clean1": "Clean1", "pima": "Pima", "liver": "Liver", "haberman": "Haberman",
          "cancer": "Cancer", "banknote": "Banknote"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
INSET_TOP, INSET_X0, INSET_W = 0.97, 0.38, 0.58   # khung zoom nằm ở góc trên-phải của trục chính
MAX_LOG_HEADROOM = 30                             # trục log: nới tối đa 30 lần so với giá trị lớn nhất, nếu hơn thì bỏ inset
CURVE_SHARE = 0.50                               # đường cong chiếm tối đa nửa dưới trục chính (vùng x của khung zoom)


def load_loss(path: Path, key: str) -> np.ndarray:
    by_epoch = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_epoch[row["epoch"]] = row[key]   # epoch ghi trùng thì giữ dòng cuối
    return np.array([by_epoch[e] for e in sorted(by_epoch)], dtype=float)


def collect(runs: Path, dataset: str, key: str) -> dict[str, np.ndarray]:
    out = {}
    for sid, _, _ in STRATEGIES:
        dirs = [d for d in runs.glob(f"{dataset}_{sid}_s*") if (d / "trace.jsonl").exists()]
        if not dirs:
            continue
        curves = [load_loss(d / "trace.jsonl", key) for d in dirs]
        n = min(len(c) for c in curves)
        out[sid] = np.stack([c[:n] for c in curves])   # (seeds, epochs)
    return out


def style(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    ax.tick_params(colors=INK2, labelsize=9)


def draw(ax, data: dict, *, log: bool, band: bool, lw: float, label: bool):
    for sid, name, color in STRATEGIES:
        y = data.get(sid)
        if y is None:
            continue
        x = np.arange(1, y.shape[1] + 1)
        mu, sd = y.mean(0), y.std(0, ddof=1)
        if band:
            lo = np.maximum(mu - sd, 1e-12) if log else mu - sd
            ax.fill_between(x, lo, mu + sd, color=color, alpha=0.15, lw=0)
        ax.plot(x, mu, color=color, lw=lw, label=name if label else None)


def means(data: dict, x0: int, x1: int) -> np.ndarray:
    """Giá trị mean của mọi chiến lược trong epoch [x0, x1] (epoch tính từ 1)."""
    return np.concatenate([y.mean(0)[x0 - 1:x1] for y in data.values()])


def main_ylim(all_data: list[dict], log: bool, zoom_x0: int, with_inset: bool) -> tuple[float, float, bool]:
    """Khoảng y chung cho hai biểu đồ + có vẽ inset được không.
    Có inset thì nới phía trên để đường cong (ở vùng x của inset) nằm nửa dưới."""
    allv = np.concatenate([means(d, 1, min(v.shape[1] for v in d.values())) for d in all_data])
    n = min(v.shape[1] for d in all_data for v in d.values())
    right = np.concatenate([means(d, max(zoom_x0, int(INSET_X0 * n)), n) for d in all_data])
    gmax, rmax = allv.max(), right.max()
    if log:
        lo = max(allv.min(), 1e-9) / 3
        top = gmax * 1.5
        if with_inset:   # rmax nằm ở CURVE_SHARE chiều cao theo thang log
            need = lo * (rmax / lo) ** (1 / CURVE_SHARE)
            if need > gmax * MAX_LOG_HEADROOM:
                return lo, top, False   # dữ liệu trải quá nhiều bậc lũy thừa: không có chỗ cho khung zoom
            top = max(top, need)
    else:
        lo = 0.0
        top = gmax * 1.05
        if with_inset:
            top = max(top, rmax / CURVE_SHARE)
    return lo, top, with_inset


def frac(v: float, lo: float, hi: float, log: bool) -> float:
    return (np.log(v / lo) / np.log(hi / lo)) if log else (v - lo) / (hi - lo)


def zoom_ylim(all_data: list[dict], log: bool, x0: int, x1: int) -> tuple[float, float]:
    """Khoảng y của khung zoom, suy ra từ mean trong [x0, x1] của cả hai thứ tự (như plot_error_loss.py)."""
    n = min(v.shape[1] for d in all_data for v in d.values())
    vals = np.concatenate([means(d, x0, min(x1, n)) for d in all_data])
    vmin, vmax = vals.min(), vals.max()
    if log:
        vmin = max(vmin, 1e-12)
        pad = (vmax / vmin) ** 0.08 if vmax > vmin else 1.1
        return vmin / pad, vmax * pad
    pad = 0.08 * ((vmax - vmin) or 1e-6)
    return vmin - pad, vmax + pad


def plot_dataset(dataset: str, key: str, log: bool, band: bool, inset: bool, zoom: tuple[int, int], out_dir: Path) -> Path | None:
    data = {name: collect(runs, dataset, key) for name, runs in SOURCES}
    if not all(data.values()):
        print(f"[skip] không có run cho {dataset}")
        return None
    all_data = list(data.values())
    n_epochs = min(v.shape[1] for d in all_data for v in d.values())
    x0, x1 = zoom[0], min(zoom[1], n_epochs)
    lo, hi, can_inset = main_ylim(all_data, log, x0, inset)
    if inset and not can_inset:
        print(f"[note] {dataset}: bỏ khung zoom (loss trải quá nhiều bậc lũy thừa ở trục log)")
        inset = False
    zlo, zhi = zoom_ylim(all_data, log, x0, x1) if inset else (None, None)
    n_seeds = sorted({v.shape[0] for d in all_data for v in d.values()})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150, facecolor="white", sharey=True)
    for ax, (name, _) in zip(axes, SOURCES):
        style(ax)
        draw(ax, data[name], log=log, band=band, lw=1.8, label=True)
        ax.set_title(name, loc="left", fontsize=11.5, color=INK, fontweight="bold")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9.5)
        ax.set_xlim(1, n_epochs)
        if log:
            ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        if inset:
            right = means(data[name], max(x0, int(INSET_X0 * n_epochs)), n_epochs).max()
            y0 = min(max(frac(right, lo, hi, log) + 0.10, 0.45), 0.70)   # không để khung zoom thấp quá / thấp hơn 30% chiều cao
            axins = ax.inset_axes([INSET_X0, y0, INSET_W, INSET_TOP - y0])
            axins.set_facecolor("white")
            draw(axins, data[name], log=log, band=band, lw=1.5, label=False)
            if log:
                axins.set_yscale("log")
            axins.set_xlim(x0, x1)
            axins.set_ylim(zlo, zhi)
            axins.tick_params(labelsize=8, colors=INK2)
            axins.grid(axis="y", color=GRID, lw=0.6)
            mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.7", lw=0.8)
    axes[0].set_ylabel(key.replace("_", " ").capitalize() + (" (log)" if log else ""), color=INK2, fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10, labelcolor=INK2)
    fig.suptitle(f"{PRETTY.get(dataset, dataset)} — {key.replace('_', ' ')}: Shuffle vs Class Block "
                 f"(mean ± 1 std, n = {'/'.join(map(str, n_seeds))} seed; khung zoom: epoch {x0}–{x1})" if inset else
                 f"{PRETTY.get(dataset, dataset)} — {key.replace('_', ' ')}: Shuffle vs Class Block "
                 f"(mean ± 1 std, n = {'/'.join(map(str, n_seeds))} seed)",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset}_{key}_shuffle_vs_class_block{'_log' if log else ''}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")   # console Windows (cp1252) không in được tiếng Việt khi qua pipe
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--loss", default="train_loss", choices=["train_loss", "val_loss"])
    ap.add_argument("--log", action="store_true", help="trục y log")
    ap.add_argument("--no-band", action="store_true", help="bỏ dải ±1 std")
    ap.add_argument("--no-inset", action="store_true", help="không vẽ khung zoom")
    ap.add_argument("--zoom", nargs=2, type=int, default=[25, 200], metavar=("X0", "X1"), help="khoảng epoch của khung zoom")
    ap.add_argument("--out", default=str(OUTPUTS / "figures" / "loss_order"))
    a = ap.parse_args()
    for ds in a.datasets:
        p = plot_dataset(ds, a.loss, a.log, not a.no_band, not a.no_inset, tuple(a.zoom), Path(a.out))
        if p:
            print(p)
