"""Author's code (re-run by the group) vs the group's code: side-by-side table with deviations.

Same measures as the paper-vs-group comparison (docs/19): delta = group - author (percentage points),
relative delta = delta / author, Welch t-test from (mean, sigma, n = 30) of both sides (two-sided),
sigma = population std (ddof = 0). Holm correction over all cells.

Inputs
  outputs/gap_analysis/author_rerun_summary.csv   author's code re-run: outputs/author_rerun (src = author_rerun)
                                                  and the input-order-fixed re-run (src = author_rerun_fixinput)
  outputs/r1_summary.csv                          group's official R1 (30 seeds, outputs/single_model)
Cells of the author's re-run that are not a valid reference are flagged:
  SPL   : self_paced / sp_ddcl_* on banknote, clean1, breast_cancer_diagnostic. Keras 3.4.1 feeds the model a
          list of columns in file order at fit time but a dict by name at predict time and Keras matches a list
          by alphabetical name, so the columns are permuted whenever file order != alphabetical (docs/18 §3.8).
  OTHER : breast_cancer_diagnostic, the three non-SPL strategies: 82-85 % vs 96 % for paper and group; the cause is not verified.

Run from ML_Project_DDDCL/:
  python tools/gap_analysis/author_vs_group_table.py                    # prints the table, writes the CSVs
  python tools/gap_analysis/author_vs_group_table.py --latex out.tex     # also writes Beamer frames
Writes outputs/gap_analysis/author_vs_group.csv and author_vs_group_by_dataset.csv.
"""
import argparse
import csv
import math
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "gap_analysis"
STRATS = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
NAME = dict(zip(STRATS, ["No Curriculum", "DDCL-Density", "DDCL-Point", "Self-Paced", "SP DDCL-Density", "SP DDCL-Point"]))
# Table 1 / Table 2 order of the paper, restricted to the 8 datasets the authors' code was re-run on
DATASETS = ["breast_cancer_diagnostic", "cancer", "haberman", "liver", "pima", "new_thyroid", "clean1", "banknote"]
LABEL = {"breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "haberman": "Haberman", "liver": "Liver Disorder",
         "pima": "Pima Diabetes", "new_thyroid": "New-Thyroid", "clean1": "Clean1", "banknote": "Banknote"}
SPL = {"self_paced", "sp_ddcl_density", "sp_ddcl_point"}
KERAS3_BUG = {"banknote", "clean1", "breast_cancer_diagnostic"}


NOTES = {  # speaker notes of the detail frames (numbers checked against the printed table)
    1: ("Bảng so sánh kết quả code tác giả chạy lại với code nhóm, đo giống cách so với paper: độ lệch bằng nhóm trừ tác giả, độ lệch tương đối, và Welch t-test. "
        "Ở Breast Cancer, cả sáu ô của code tác giả đều không dùng làm tham chiếu: ba chiến lược SPL bị lỗi ghép cột của Keras 3 và chỉ đạt 54 đến 60 phần trăm, còn ba chiến lược còn lại đạt 83 đến 85 phần trăm so với khoảng 96,5 của nhóm và của paper, chưa rõ nguyên nhân. "
        "Khi chạy lại SPL với thứ tự cột đã sửa, kết quả là 85,2 đến 86,7 phần trăm, vẫn thấp hơn nhóm. Ở Cancer, độ lệch không quá 0,7 điểm và không ô nào có p dưới 0,05."),
    2: ("Ở Haberman, nhóm cao hơn code tác giả từ 1,9 đến 5,5 điểm; năm trong sáu ô có p dưới 0,05 nhưng không ô nào còn ý nghĩa sau hiệu chỉnh Holm. "
        "Code tác giả chạy lại cho trung bình 67,1 phần trăm, sát số 67,4 của paper, nên khác biệt nằm giữa nhóm và code tác giả, phù hợp với giải thích về kiến trúc mạng. "
        "Ở Liver, độ lệch không quá 1,6 điểm và không ô nào có ý nghĩa."),
    3: ("Ở Pima, độ lệch không quá 1,3 điểm và không ô nào có ý nghĩa. Ở New-Thyroid, No Curriculum của code tác giả chỉ đạt 84,9 phần trăm so với 95,6 của nhóm, chênh 10,7 điểm và còn ý nghĩa sau Holm; "
        "nguyên nhân là code tác giả bỏ phần đuôi mỗi epoch, luôn thuộc lớp cuối. DDCL-Point lệch 4,2 điểm (p bằng 0,003, chưa qua Holm). DDCL-Density thì code tác giả cao hơn nhóm 1,95 điểm."),
    4: ("Ở Clean1, ba chiến lược SPL của code tác giả bị lỗi ghép cột của Keras 3 (53 đến 57 phần trăm) nên không dùng làm tham chiếu; khi sửa thứ tự cột, kết quả là 89,8 đến 93,0 phần trăm. "
        "Với ba chiến lược còn lại, No Curriculum lệch 5,6 điểm và DDCL-Point lệch 3,8 điểm (p khoảng 0,03), nhưng độ lệch chuẩn của code tác giả lớn (13,4 và 8,5). "
        "Ở Banknote, ba chiến lược không SPL lệch không quá 0,15 điểm vì nhóm đạt 100 phần trăm; ba chiến lược SPL của code tác giả bị lỗi Keras 3 nên bị loại."),
}
NOTE_SUMMARY = ("Tóm tắt theo tập, chỉ tính các ô hợp lệ, tức bỏ các ô bị lỗi ghép cột của Keras 3 hoặc thấp bất thường chưa rõ nguyên nhân. "
                "Ở Cancer, Liver, Pima và Banknote, code nhóm và code tác giả cho kết quả gần nhau, độ lệch tuyệt đối trung bình dưới 1 điểm. "
                "Nhóm cao hơn tác giả ở Haberman (4,2 điểm), New-Thyroid (2,3 điểm) và Clean1 (3,3 điểm). Trong các ô hợp lệ, chỉ No Curriculum của New-Thyroid còn ý nghĩa sau hiệu chỉnh Holm. "
                "Breast Cancer không có ô hợp lệ nào. Chín ô SPL ở Banknote, Clean1 và Breast Cancer lệch 36 đến 43 điểm vì lỗi Keras 3, nên chỉ được nêu để minh bạch, không dùng để kết luận.")


def flag(ds, strat):
    if ds in KERAS3_BUG and strat in SPL:
        return "SPL"
    if ds == "breast_cancer_diagnostic":
        return "OTHER"
    return ""


def load():
    author, fix = {}, {}
    with open(OUT / "author_rerun_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tgt = author if r["src"] == "author_rerun" else fix
            tgt[(r["ds"], r["strat"])] = (float(r["author_mean"]), float(r["author_sd"]), int(float(r["n"])))
    group = {}
    with open(ROOT / "outputs" / "r1_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            group[(r["dataset_id"], r["strategy"])] = (float(r["mean_accuracy_pct"]), float(r["std_accuracy_ddof0"]), int(r["seeds_completed"]))
    return author, fix, group


def welch(m1, s1, n1, m2, s2, n2):
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    if v1 + v2 == 0:
        return float("nan"), float("nan"), 1.0 if m1 == m2 else 0.0
    t = (m1 - m2) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return t, df, 2 * stats.t.sf(abs(t), df)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def build():
    author, fix, group = load()
    cells = []
    for ds in DATASETS:
        for s in STRATS:
            am, asd, an = author[(ds, s)]
            gm, gsd, gn = group[(ds, s)]
            t, df, p = welch(gm, gsd, gn, am, asd, an)
            c = dict(dataset=ds, strategy=s, author_mean=am, author_sd=asd, author_n=an, group_mean=gm, group_sd=gsd, group_n=gn,
                     delta=gm - am, delta_rel_pct=100 * (gm - am) / am, t=t, df=df, p=p, flag=flag(ds, s))
            if (ds, s) in fix:
                fm, fsd, fn = fix[(ds, s)]
                _, _, pf = welch(gm, gsd, gn, fm, fsd, fn)
                c.update(author_fix_mean=fm, author_fix_sd=fsd, delta_vs_fix=gm - fm, p_vs_fix=pf)
            cells.append(c)
    for c, ph in zip(cells, holm([c["p"] for c in cells])):
        c["p_holm"] = ph
    return cells


def summarise(cells):
    rows = []
    for ds in DATASETS:
        cs = [c for c in cells if c["dataset"] == ds]
        valid = [c for c in cs if not c["flag"]]
        row = dict(dataset=ds, cells=len(cs), valid_cells=len(valid))
        if valid:
            row.update(author_mean=sum(c["author_mean"] for c in valid) / len(valid), group_mean=sum(c["group_mean"] for c in valid) / len(valid),
                       mean_delta=sum(c["delta"] for c in valid) / len(valid), mean_abs_delta=sum(abs(c["delta"]) for c in valid) / len(valid),
                       p_lt_005=sum(c["p"] < 0.05 for c in valid), p_holm_lt_005=sum(c["p_holm"] < 0.05 for c in valid))
        rows.append(row)
    return rows


def sgn(x, nd=2, pct=False):
    s = f"{abs(x):.{nd}f}" + ("\\%" if pct else "")
    return ("$-$" if x < 0 else "+") + s


def fmt_p_tex(p):
    s = "$<$0.001" if p < 0.001 else f"{p:.3f}"
    return "{\\bfseries " + s + "}" if p < 0.05 else s


def latex_frames(cells):
    mark = {"SPL": "$^{\\dagger}$", "OTHER": "$^{\\ddagger}$", "": ""}
    foot = ("{\\tiny $\\Delta$ = nhóm $-$ tác giả (điểm \\%); $\\Delta$ (\\%) = $\\Delta$ / tác giả. Welch $t$-test ($n = 30$ mỗi bên), in đậm khi $p < 0.05$. "
            "$^{\\dagger}$ SPL lỗi ghép cột của Keras 3; $^{\\ddagger}$ thấp bất thường, chưa rõ nguyên nhân.}")
    frames = []
    pairs = [DATASETS[i:i + 2] for i in range(0, len(DATASETS), 2)]
    for k, pair in enumerate(pairs, 1):
        lines = ["\\begin{frame}{Code Tác Giả Và Code Nhóm (%d/%d)}" % (k, len(pairs)), "\\scriptsize", "\\centering",
                 "\\renewcommand{\\arraystretch}{1.08}", "\\setlength{\\tabcolsep}{3.5pt}",
                 "\\begin{tabular}{@{}p{2.7cm}p{2.6cm}rrrrr@{}}", "\\toprule",
                 "\\textbf{Tập} & \\textbf{Chiến lược} & \\textbf{Code tác giả} & \\textbf{Code nhóm} & \\textbf{$\\Delta$ (điểm)} & \\textbf{$\\Delta$ (\\%)} & \\textbf{$p$} \\\\",
                 "\\midrule"]
        for j, ds in enumerate(pair):
            for i, c in enumerate([c for c in cells if c["dataset"] == ds]):
                first = LABEL[ds] if i == 0 else ""
                lines.append(f"{first} & {NAME[c['strategy']]} & {c['author_mean']:.2f} $\\pm$ {c['author_sd']:.2f}{mark[c['flag']]} & "
                             f"{c['group_mean']:.2f} $\\pm$ {c['group_sd']:.2f} & {sgn(c['delta'])} & {sgn(c['delta_rel_pct'], pct=True)} & {fmt_p_tex(c['p'])} \\\\")
            lines.append("\\midrule" if j < len(pair) - 1 else "\\bottomrule")
        lines += ["\\end{tabular}", "", "\\vfill", foot, "\\note{" + NOTES[k] + "}", "\\end{frame}", ""]
        frames.append("\n".join(lines))
    return frames


def summary_frame(cells, summ):
    n_holm = sum(r.get("p_holm_lt_005", 0) for r in summ if r["valid_cells"])
    lines = ["\\begin{frame}{Code Tác Giả Và Code Nhóm: Tóm Tắt Theo Tập}", "\\scriptsize", "\\centering",
             "\\renewcommand{\\arraystretch}{1.2}", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}p{2.6cm}crrrrc@{}}", "\\toprule",
             "\\textbf{Tập} & \\textbf{Ô hợp lệ} & \\textbf{Tác giả} & \\textbf{Nhóm} & \\textbf{$\\Delta$ TB} & \\textbf{$|\\Delta|$ TB} & \\textbf{Ô $p < 0.05$} \\\\", "\\midrule"]
    for r in summ:
        if r["valid_cells"]:
            lines.append(f"{LABEL[r['dataset']]} & {r['valid_cells']}/{r['cells']} & {r['author_mean']:.2f} & {r['group_mean']:.2f} & {sgn(r['mean_delta'])} & "
                         f"{r['mean_abs_delta']:.2f} & {r['p_lt_005']}/{r['valid_cells']} \\\\")
        else:
            lines.append(f"{LABEL[r['dataset']]} & 0/{r['cells']} & -- & -- & -- & -- & -- \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "", "\\vfill",
              "{\\tiny TB: trung bình các ô \\textbf{hợp lệ} (bỏ ô $^{\\dagger}$ SPL bị lỗi ghép cột của Keras 3 và ô $^{\\ddagger}$ thấp bất thường chưa rõ nguyên nhân); "
              "$\\Delta$ = nhóm $-$ tác giả (điểm \\%). Ô $p < 0.05$: Welch $t$-test, chưa hiệu chỉnh. "
              f"Sau hiệu chỉnh Holm trên 48 ô, trong các ô hợp lệ còn {n_holm} ô có ý nghĩa (New-Thyroid, No Curriculum).}}",
              "\\note{" + NOTE_SUMMARY + "}", "\\end{frame}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latex", type=Path, default=None, help="write the Beamer frames (with NOTE_PLACEHOLDER_k lines) to this file")
    args = ap.parse_args()
    cells = build()
    summ = summarise(cells)
    for name, rows in (("author_vs_group.csv", cells), ("author_vs_group_by_dataset.csv", summ)):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print("dataset | strategy | author mean±sd | group mean±sd | delta | rel% | p | holm | flag")
    for c in cells:
        print(f"{c['dataset'][:12]:12s} {c['strategy'][:15]:15s} {c['author_mean']:6.2f}±{c['author_sd']:5.2f} {c['group_mean']:6.2f}±{c['group_sd']:5.2f} "
              f"{c['delta']:+6.2f} {c['delta_rel_pct']:+6.1f}% p={c['p']:.3f} holm={c['p_holm']:.3f} {c['flag']}")
    print("\nby dataset (valid cells only):")
    for r in summ:
        if r["valid_cells"]:
            print(f"{r['dataset']:26s} valid {r['valid_cells']}/{r['cells']}  author {r['author_mean']:.2f}  group {r['group_mean']:.2f}  mean delta {r['mean_delta']:+.2f}  "
                  f"mean|delta| {r['mean_abs_delta']:.2f}  p<0.05: {r['p_lt_005']}  Holm<0.05: {r['p_holm_lt_005']}")
        else:
            print(f"{r['dataset']:26s} valid 0/{r['cells']}")
    if args.latex:
        body = "\n".join([summary_frame(cells, summ)] + latex_frames(cells))
        args.latex.write_text("% BEGIN author_vs_group (generated by tools/gap_analysis/author_vs_group_table.py)\n" + body + "% END author_vs_group\n", encoding="utf-8")
        print("wrote", args.latex)


if __name__ == "__main__":
    main()
