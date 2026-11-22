"""Vẽ ảnh Table 4 (bố cục như paper Dynamic DDCL, cùng kiểu với make_paper_tables.py).

Table 4 so sánh Dynamic DDCL với các phương pháp curriculum khác trên các dataset có kết quả đối thủ.
  - Các phương pháp đối thủ (SPAL, UFS_SP, SPKC, ClusterGAN, WSPLBF): số liệu cố định, chép từ Table 4 của paper
    (xem COMPETITORS bên dưới), không tính lại.
  - Dynamic DDCL: Average (test accuracy trung bình trên các seed) cao nhất trong các mô hình DDCL của phase 1
    (R1, mặc định outputs/single_model). Không xét No Curriculum và Self-Paced (SPL thuần); tức là chọn trong
    DDCL-Density, DDCL-Point, SP DDCL-Density, SP DDCL-Point.

Mặc định không in đậm và không tô nền xám (--bold in đậm hàng Dynamic DDCL, --stripes tô nền xám nhạt).
Biến thể được chọn cho từng dataset luôn được in ra console; --show-variant ghi thêm tên biến thể vào ảnh.

Cách chạy (từ thư mục gốc dự án):
    python tools/report/make_paper_table4.py
    python tools/report/make_paper_table4.py --runs-dir outputs/single_model --dpi 300 --show-variant

Ra: <out-dir>/table4_<tag>.png (mặc định out-dir = outputs/figures, tag = tên thư mục runs).
"""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_paper_tables import load_accuracies  # noqa: E402

# Dynamic DDCL chỉ chọn trong các mô hình DDCL (bỏ No Curriculum và Self-Paced/SPL thuần).
DDCL_CANDIDATES = [
    ("ddcl_density", "DDCL-Density"),
    ("ddcl_point", "DDCL-Point"),
    ("sp_ddcl_density", "SP DDCL-Density"),
    ("sp_ddcl_point", "SP DDCL-Point"),
]
DDCL_YEAR = "2024"

# (dataset_id, nhãn hiển thị, [(phương pháp, năm, accuracy %)]) - số liệu cố định của paper (Table 4).
COMPETITORS = [
    ("new_thyroid", "New-Thyroid", [("SPAL", "2019", 93.50)]),
    ("isolet", "ISOLET", [("UFS_SP (SPL)", "2020", 61.47), ("SPKC (SPL)", "2020", 62.30)]),
    ("optical_digits", "Optical Recognition\nHandwritten Digits", [("ClusterGAN", "2023", 85.00)]),
    ("clean1", "Clean1", [("SPAL", "2019", 78.80)]),
    ("banknote", "Banknote", [("WSPLBF", "2024", 98.29)]),
]


def fmt(value: float, decimals: int) -> str:
    """Làm tròn nửa lên (93.125 -> 93.13), tránh làm tròn nửa-về-chẵn của f-string (93.125 -> 93.12)."""
    return str(Decimal(repr(round(value, 6))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def best_dynamic_ddcl(runs_dir: Path, dataset: str):
    """(accuracy trung bình cao nhất, tên biến thể, số seed) trong các mô hình DDCL; None nếu chưa có run."""
    best = None
    for sid, sname in DDCL_CANDIDATES:
        a = load_accuracies(runs_dir, dataset, sid)
        if a.size == 0:
            continue
        # làm tròn để đồng hạng (sai số số thực) giữ biến thể đứng trước
        cand = (round(float(a.mean()), 6), sname, int(a.size))
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def draw_table4(runs_dir: Path, out_path: Path, decimals: int, dpi: int, font: str,
                use_bold: bool = False, use_stripes: bool = False, show_variant: bool = False) -> None:
    blocks = []
    for ds, label, others in COMPETITORS:
        best = best_dynamic_ddcl(runs_dir, ds)
        if best is None:
            print(f"[!] {ds}: chưa có run DDCL trong {runs_dir}; hiện n/a", file=sys.stderr)
            dd_acc, dd_name = None, "Dynamic DDCL"
        else:
            dd_acc = best[0]
            dd_name = f"Dynamic DDCL ({best[1]})" if show_variant else "Dynamic DDCL"
            print(f"[i] {ds}: Dynamic DDCL = {best[1]} ({fmt(dd_acc, decimals)}%, {best[2]} seed)")
        rows = [(m, y, fmt(v, decimals), False) for m, y, v in others]
        rows.append((dd_name, DDCL_YEAR, fmt(dd_acc, decimals) if dd_acc is not None else "n/a", True))
        blocks.append((label, rows))

    row_h, pad_top, pad_bot, block_gap = 0.215, 0.12, 0.10, 0.07
    header_h = 0.34
    n_rows_total = sum(len(r) for _, r in blocks)
    height = pad_top + header_h + n_rows_total * row_h + len(blocks) * block_gap + pad_bot
    width = 6.4

    x_ds, x_m, x_y, x_a = 0.10, 1.88, 4.00, 5.05
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [font, "STIXGeneral", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    fs = 9.2

    fig = plt.figure(figsize=(width, height), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    y = pad_top
    ax.plot([0.02, width - 0.02], [y, y], color="black", lw=1.6)  # đường đầu bảng
    y_mid = y + header_h / 2
    ax.text(x_ds, y_mid, "Dataset", va="center", ha="left", fontsize=fs)
    ax.text(x_m, y_mid, "Method", va="center", ha="left", fontsize=fs)
    ax.text(x_y, y_mid, "Year", va="center", ha="left", fontsize=fs)
    ax.text(x_a, y_mid, "Accuracy %", va="center", ha="left", fontsize=fs)
    y += header_h
    ax.plot([0.02, width - 0.02], [y, y], color="black", lw=0.8)  # dưới tiêu đề
    y += block_gap / 2

    for bi, (label, rows) in enumerate(blocks):
        y0 = y
        for i, (method, year, acc, is_ddcl) in enumerate(rows):
            yc = y0 + (i + 0.5) * row_h
            if use_stripes and i % 2 == 0:
                ax.add_patch(plt.Rectangle((x_m - 0.08, y0 + i * row_h), width - x_m - 0.04, row_h,
                                           facecolor="#efefef", edgecolor="none", zorder=0))
            weight = "bold" if (use_bold and is_ddcl) else "normal"
            color = "#888888" if acc == "n/a" else "black"
            ax.text(x_m, yc, method, va="center", ha="left", fontsize=fs, fontweight=weight)
            ax.text(x_y, yc, year, va="center", ha="left", fontsize=fs, fontweight=weight)
            ax.text(x_a, yc, acc, va="center", ha="left", fontsize=fs, fontweight=weight, color=color)
        ax.text(x_ds, y0 + len(rows) / 2 * row_h, label, va="center", ha="left", fontsize=fs, linespacing=1.25)
        y = y0 + len(rows) * row_h + block_gap
        is_last = bi == len(blocks) - 1
        ax.plot([0.02, width - 0.02], [y - block_gap / 2, y - block_gap / 2],
                color="black", lw=1.6 if is_last else 0.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[+] {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/single_model"), help="runs phase 1 (R1)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--tag", default=None, help="hậu tố tên file (mặc định: tên thư mục runs)")
    ap.add_argument("--decimals", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--bold", action="store_true", help="in đậm hàng Dynamic DDCL (mặc định: không in đậm)")
    ap.add_argument("--stripes", action="store_true", help="tô nền xám nhạt xen kẽ (mặc định: không tô)")
    ap.add_argument("--show-variant", action="store_true", help="ghi tên biến thể được chọn vào ảnh")
    ap.add_argument("--font", default="Times New Roman", help="font serif ưu tiên (mặc định rơi về STIX/DejaVu Serif)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"[-] Không thấy thư mục runs: {args.runs_dir}")
    tag = args.tag or args.runs_dir.name
    draw_table4(args.runs_dir, args.out_dir / f"table4_{tag}.png", args.decimals, args.dpi, args.font,
                use_bold=args.bold, use_stripes=args.stripes, show_variant=args.show_variant)


if __name__ == "__main__":
    main()
