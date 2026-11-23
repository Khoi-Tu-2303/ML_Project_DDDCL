"""Vẽ Fig. 5 (bố cục như paper Dynamic DDCL): so sánh kết quả không có và có DDCL trên từng dataset.

Mỗi dataset có 3 cột (cùng một màu):
  1. No Curriculum
  2. Self-Paced (SPL)
  3. Kết quả tốt nhất trong các mô hình DDCL (Average cao nhất trong DDCL-Density, DDCL-Point,
     SP DDCL-Density, SP DDCL-Point); tên biến thể được chọn ghi ngay dưới cột.
Giá trị là test accuracy trung bình trên các seed của phase 1 (R1, mặc định outputs/single_model).

Dùng trong code:
    from make_paper_fig5 import plot_fig5
    plot_fig5(Path("outputs/single_model"), Path("outputs/figures/fig5.png"))

Cách chạy (từ thư mục gốc dự án):
    python tools/plot/make_paper_fig5.py
    python tools/plot/make_paper_fig5.py --runs-dir outputs/single_model --dpi 300 --ymin 50

Ra: <out-dir>/fig5_<tag>.png (mặc định out-dir = outputs/figures, tag = tên thư mục runs).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))  # make_paper_table4 / make_paper_tables live in tools/report
from make_paper_table4 import best_dynamic_ddcl  # noqa: E402
from make_paper_tables import load_accuracies  # noqa: E402

# (dataset_id, nhãn trong chú thích) theo thứ tự của paper
DATASETS = [
    ("breast_cancer_diagnostic", "Breast Cancer Diagnostic"),
    ("cancer", "Cancer"),
    ("haberman", "Haberman"),
    ("liver", "Liver Disorder"),
    ("pima", "Pima Indians Diabetes"),
    ("new_thyroid", "New-Thyroid"),
    ("isolet", "ISOLET"),
    ("optical_digits", "O.R Handwritten Digits"),
    ("clean1", "Clean1"),
    ("banknote", "Banknote"),
]


def ddcl_label(name: str) -> str:
    """'SP DDCL-Density' -> 'SP DDCL (Density)' (cách ghi trong paper)."""
    base, _, kind = name.partition("-")
    return f"{base} ({kind})" if kind else name


def collect_fig5_data(runs_dir: Path) -> list[dict]:
    """Với mỗi dataset có run: accuracy trung bình (%) của No Curriculum, Self-Paced và DDCL tốt nhất."""
    data = []
    for ds, label in DATASETS:
        nc = load_accuracies(runs_dir, ds, "no_curriculum")
        sp = load_accuracies(runs_dir, ds, "self_paced")
        best = best_dynamic_ddcl(runs_dir, ds)
        if nc.size == 0 or sp.size == 0 or best is None:
            print(f"[!] {ds}: thiếu run (No Curriculum / Self-Paced / DDCL) trong {runs_dir}; bỏ qua", file=sys.stderr)
            continue
        data.append({
            "dataset": ds,
            "label": label,
            "bars": [
                ("No Curriculum", float(nc.mean())),
                ("Self-Paced", float(sp.mean())),
                (ddcl_label(best[1]), float(best[0])),
            ],
        })
        print(f"[i] {ds}: No Curriculum {nc.mean():.2f} | Self-Paced {sp.mean():.2f} | {best[1]} {best[0]:.2f}")
    return data


def plot_fig5(runs_dir: Path, out_path: Path, dpi: int = 200, ymin: float = 60.0, ymax: float = 110.0,
              title: str = "Comparison of results without and with DDCL") -> Path:
    data = collect_fig5_data(runs_dir)
    if not data:
        raise SystemExit(f"[-] Không có dataset nào đủ run trong {runs_dir}")

    fig, ax = plt.subplots(figsize=(11.5, 7.0), dpi=dpi)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    tick_pos, tick_labels = [], []
    for gi, d in enumerate(data):
        color = colors[gi % len(colors)]
        for bi, (name, value) in enumerate(d["bars"]):
            x = gi * 3 + bi
            ax.bar(x, value, width=0.8, color=color, label=d["label"] if bi == 0 else None)
            tick_pos.append(x)
            tick_labels.append(name)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=9)
    ax.set_xlim(-1.4, len(tick_pos) + 0.4)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(np.arange(ymin, 100.01, 5))
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title(title)
    # chú thích đặt phía trên các cột thấp (Haberman, Liver, Pima) để không che cột nào
    ax.legend(loc="upper left", bbox_to_anchor=(0.26, 0.99), fontsize=9.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"[+] {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/single_model"), help="runs phase 1 (R1)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--tag", default=None, help="hậu tố tên file (mặc định: tên thư mục runs)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--ymin", type=float, default=60.0, help="cận dưới trục y (paper: 60)")
    ap.add_argument("--ymax", type=float, default=110.0, help="cận trên trục y (chừa chỗ cho chú thích)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"[-] Không thấy thư mục runs: {args.runs_dir}")
    tag = args.tag or args.runs_dir.name
    plot_fig5(args.runs_dir, args.out_dir / f"fig5_{tag}.png", dpi=args.dpi, ymin=args.ymin, ymax=args.ymax)


if __name__ == "__main__":
    main()
