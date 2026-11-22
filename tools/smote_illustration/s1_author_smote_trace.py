"""Trace SMOTE of the authors' code (DDCL/dataset.py, unmodified) on the real datasets.

For every dataset: per-quantile class counts, which quantiles the code marks as "smallest",
which of those pass the `sufficient_samples` test (every class > KNN_VALUE = 3), and how many
synthetic rows SMOTE adds. Repeats over seeds because the quantile grid comes from a KDE of the
data (deterministic) but SMOTE itself has no random_state (random each run).
Output: outputs/smote_illustration/s1_author_smote_trace.csv / .md
Run with the author's TF environment:  ../.venv-author-tf/Scripts/python.exe tools/smote_illustration/s1_author_smote_trace.py
"""
import io, os, re, sys, contextlib
os.environ["MPLBACKEND"] = "Agg"; os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT.parent / "DDCL"; sys.path.insert(0, str(AUTHOR))
import numpy as np, pandas as pd
from dataset import Dataset
from constants import CLASS_COL

OUT = ROOT / "outputs" / "smote_illustration"; OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"haberman": "Haberman", "liver": "Liver Disorder", "pima": "Pima Indians Diabetes",
         "new_thyroid": "New-Thyroid", "cancer": "Cancer"}
rows, md = [], ["# S1 - Vết SMOTE của code tác giả (dataset.py nguyên văn)", ""]
for key, name in NAMES.items():
    csv = AUTHOR / "RealData/ecols" / f"{name}.csv"
    d = Dataset(str(csv), CLASS_COL)
    with contextlib.redirect_stdout(io.StringIO()):
        d.calculate_centroids(); d.determine_quantiles()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        d.assign_quantiles()
    summary = None
    # re-derive the summary table the code builds (class counts per quantile)
    cnt = {}
    for g, lab in zip(d.all_data, d.CLASS_LABELS):
        cnt[lab] = [int((g[d.QUANTILE_COL_NAME] == q + 1).sum()) for q in range(d.max_quantiles)]
    tab = pd.DataFrame(cnt, index=range(1, d.max_quantiles + 1)); tab["total"] = tab.sum(axis=1)
    smallest = list(d.smallest_quantiles)
    n_rep, added = 20, []
    for rep in range(n_rep):
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            out = d.divide_by_quantile(True, False)
        a = sum(int(m.group(2)) - int(m.group(1)) for m in re.finditer(r"oversampled from (\d+) points to (\d+)", b.getvalue()))
        added.append(a)
    classes = [c for c in tab.columns if c != "total"]
    ok = [q for q in tab.index if all(tab.loc[q, c] > d.KNN_VALUE for c in classes)]
    triggered = [q for q in smallest if q in ok]
    rows.append({"dataset": key, "n": len(d.data), "n_quantiles": d.max_quantiles, "smallest_quantiles": smallest,
                 "all_classes_gt3": ok, "smote_quantiles": triggered,
                 "synthetic_mean": float(np.mean(added)), "synthetic_min": min(added), "synthetic_max": max(added)})
    md += [f"## {key} (n = {len(d.data)}, {d.max_quantiles} quantile)", "",
           "| quantile | " + " | ".join(f"lớp {c}" for c in classes) + " | tổng | nằm trong nửa nhỏ nhất | mọi lớp > 3 | SMOTE chạy |",
           "|---|" + "---|" * (len(classes) + 4)]
    for q in tab.index:
        md.append(f"| {q} | " + " | ".join(str(tab.loc[q, c]) for c in classes) + f" | {tab.loc[q,'total']} | "
                  f"{'có' if q in smallest else ''} | {'có' if q in ok else ''} | {'có' if q in triggered else ''} |")
    md += ["", f"Mẫu tổng hợp thêm vào (20 lần chạy SMOTE): {np.mean(added):.1f} (min {min(added)}, max {max(added)}); "
               f"{100*np.mean(added)/(len(d.data)+np.mean(added)):.1f}% của pool sau SMOTE.", ""]
pd.DataFrame(rows).to_csv(OUT / "s1_author_smote_trace.csv", index=False)
(OUT / "s1_author_smote_trace.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
