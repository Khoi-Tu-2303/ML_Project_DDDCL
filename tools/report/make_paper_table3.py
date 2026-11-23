"""Vẽ ảnh Table 3 (bố cục như paper Dynamic DDCL, cùng kiểu với make_paper_tables.py) từ kết quả ensemble.

Mỗi dataset 3 hàng: mô hình đơn lẻ tốt nhất (Average cao nhất trong 5 mô hình DDCL, không tính No Curriculum),
Standard Ensemble, DDCL Ensemble. Cột Worst % / Best % / Average ±σ là test accuracy trên các seed
(std mẫu, ddof=1). Paper ghi n/a cho Worst/Best của ensemble (chỉ một lần chạy); ở đây là giá trị thật trên 30 seed.
Mặc định: không in đậm và không tô nền xám. Dùng --bold để in đậm hàng có Average cao nhất (duy nhất)
trong từng dataset (giống paper) và --stripes để tô nền xám nhạt xen kẽ.

Dữ liệu đọc từ <runs_dir> do tools/run/run_ensemble.py ghi (xem tools/report/make_table3.py).

Cách chạy (từ thư mục gốc dự án):
    python tools/report/make_paper_table3.py
    python tools/report/make_paper_table3.py --config configs/ensemble.yaml --dpi 300
    python tools/report/make_paper_table3.py --include-no-curriculum --bold --stripes

Ra: <out-dir>/table3_<tag>.png (mặc định out-dir = outputs/figures, tag = tên thư mục kết quả).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_table3 import SINGLE_LABELS, build_rows  # noqa: E402
from dddcl.runner import load_yaml_or_json_config  # noqa: E402

# Nhãn dataset xuống dòng cho gọn (đúng như paper)
WRAPPED_LABELS = {
    "Breast Cancer Wisconsin (Diagnostic)": "Breast Cancer\nWisconsin\n(Diagnostic)",
    "Optical Recognition Handwritten Digits": "Optical Recognition\nHandwritten Digits",
}


def draw_table3(rows: list[dict], out_path: Path, decimals: int, dpi: int, font: str,
                use_bold: bool = False, use_stripes: bool = False) -> None:
    blocks: list[list[dict]] = []
    for r in rows:
        if not blocks or blocks[-1][0]["dataset"] != r["dataset"]:
            blocks.append([])
        blocks[-1].append(r)

    n_rows = 3
    row_h, pad_top, pad_bot, block_gap = 0.215, 0.12, 0.10, 0.07
    header_h = 0.34
    height = pad_top + header_h + len(blocks) * (n_rows * row_h + block_gap) + pad_bot
    width = 6.4

    x_ds, x_sc, x_w, x_b, x_a = 0.10, 1.88, 3.50, 4.45, 5.38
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
    ax.text(x_sc, y_mid, "Test Scenario", va="center", ha="left", fontsize=fs)
    ax.text(x_w, y_mid, "Worst %", va="center", ha="left", fontsize=fs)
    ax.text(x_b, y_mid, "Best %", va="center", ha="left", fontsize=fs)
    ax.text(x_a, y_mid, r"Average $\pm\sigma$", va="center", ha="left", fontsize=fs)
    y += header_h
    ax.plot([0.02, width - 0.02], [y, y], color="black", lw=0.8)  # dưới tiêu đề
    y += block_gap / 2

    for bi, block in enumerate(blocks):
        y0 = y
        for i, r in enumerate(block):
            yc = y0 + (i + 0.5) * row_h
            if use_stripes and i % 2 == 0:  # nền xám nhạt ở hàng 1 và 3
                ax.add_patch(plt.Rectangle((x_sc - 0.08, y0 + i * row_h), width - x_sc - 0.04, row_h,
                                           facecolor="#efefef", edgecolor="none", zorder=0))
            weight = "bold" if (use_bold and r["bold"]) else "normal"
            ax.text(x_sc, yc, r["scenario"], va="center", ha="left", fontsize=fs, fontweight=weight)
            ax.text(x_w, yc, f"{r['worst']:.{decimals}f}", va="center", ha="left", fontsize=fs, fontweight=weight)
            ax.text(x_b, yc, f"{r['best']:.{decimals}f}", va="center", ha="left", fontsize=fs, fontweight=weight)
            ax.text(x_a, yc, f"{r['mean']:.{decimals}f} ±{r['std']:.{decimals}f}", va="center", ha="left",
                    fontsize=fs, fontweight=weight)
        label = WRAPPED_LABELS.get(block[0]["dataset"], block[0]["dataset"])
        ax.text(x_ds, y0 + n_rows / 2 * row_h, label, va="center", ha="left", fontsize=fs, linespacing=1.25)
        y = y0 + n_rows * row_h + block_gap
        is_last = bi == len(blocks) - 1
        ax.plot([0.02, width - 0.02], [y - block_gap / 2, y - block_gap / 2],
                color="black", lw=1.6 if is_last else 0.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[+] {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/ensemble.yaml"), help="config ensemble (datasets, seeds, runs_dir)")
    ap.add_argument("--ensemble-dir", type=Path, default=None, help="thư mục kết quả (mặc định: runs_dir trong config)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--tag", default=None, help="hậu tố tên file (mặc định: tên thư mục kết quả)")
    ap.add_argument("--decimals", type=int, default=3)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--bold", action="store_true", help="in đậm hàng có Average cao nhất (mặc định: không in đậm)")
    ap.add_argument("--stripes", action="store_true", help="tô nền xám nhạt xen kẽ (mặc định: không tô)")
    ap.add_argument("--include-no-curriculum", action="store_true", help="cho No Curriculum tranh vị trí mô hình đơn lẻ tốt nhất")
    ap.add_argument("--font", default="Times New Roman", help="font serif ưu tiên (mặc định rơi về STIX/DejaVu Serif)")
    args = ap.parse_args()

    cfg = load_yaml_or_json_config(args.config)
    ens_dir = args.ensemble_dir or Path(cfg.get("runs_dir", "outputs/ensemble"))
    if not ens_dir.is_dir():
        sys.exit(f"[-] Không thấy thư mục kết quả: {ens_dir}")
    strategies = [s for s in SINGLE_LABELS if args.include_no_curriculum or s != "no_curriculum"]
    rows = build_rows(ens_dir, cfg.get("datasets", []), cfg.get("seeds", list(range(30))), strategies)
    if not rows:
        sys.exit(f"[-] Không có kết quả nào trong {ens_dir}")

    tag = args.tag or ens_dir.name
    draw_table3(rows, args.out_dir / f"table3_{tag}.png", args.decimals, args.dpi, args.font,
                use_bold=args.bold, use_stripes=args.stripes)


if __name__ == "__main__":
    main()
