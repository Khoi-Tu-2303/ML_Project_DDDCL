"""Tổng hợp E7: pipeline nhóm trên file tác giả (A), phần bù đúng (B), và chia 70/20/10 của nhóm (G, outputs/ensemble)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "ensemble_gap"
E7 = G / "e7_group_pipeline"
PAPER = {"haberman": (96.774, 90.323), "liver": (97.059, 85.294), "pima": (88.312, 87.013), "new_thyroid": (100.0, 95.455)}
recs = [json.loads(p.read_text(encoding="utf-8")) for c in "AB" for p in (E7 / c).glob("*_s*.json")]
df = pd.DataFrame(recs)
df.drop(columns=["member_acc"]).to_csv(G / "e7_group_pipeline_runs.csv", index=False)

def grp(ds, ens):
    v = [json.loads(p.read_text(encoding="utf-8"))["metrics"]["accuracy"] * 100
         for p in (ROOT / "outputs" / "ensemble").glob(f"{ds}_{ens}_s*/metrics.json")]
    return np.array(v)

rows = []
for ds, (pd_, ps) in PAPER.items():
    for cond in ("A", "B"):
        x = df[(df.dataset == ds) & (df.condition == cond)]
        rows.append({"dataset": ds, "protocol": cond, "n": len(x), "ddcl": 100 * x.ddcl_ensemble_acc.mean(), "ddcl_sd": 100 * x.ddcl_ensemble_acc.std(ddof=1),
                     "std": 100 * x.standard_ensemble_acc.mean(), "std_sd": 100 * x.standard_ensemble_acc.std(ddof=1),
                     "member": 100 * x.member_mean_acc.mean(), "seen": x.frac_test_value_in_train.mean(),
                     "disagree": x.ddcl_disagreement.mean(), "ddcl_ge_std": float((x.ddcl_ensemble_acc >= x.standard_ensemble_acc).mean())})
    gd, gs = grp(ds, "ddcl_6strategy"), grp(ds, "standard_nn_svm")
    rows.append({"dataset": ds, "protocol": "G", "n": len(gd), "ddcl": gd.mean(), "ddcl_sd": gd.std(ddof=1), "std": gs.mean(), "std_sd": gs.std(ddof=1),
                 "ddcl_ge_std": float((gd >= gs).mean())})
    rows.append({"dataset": ds, "protocol": "paper", "n": 1, "ddcl": pd_, "std": ps})
out = pd.DataFrame(rows)
out.to_csv(G / "e7_group_pipeline_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(2).to_string(index=False))
L = ["# E7 - Pipeline của nhóm đọc hai file của tác giả", "",
     "| Tập | Giao thức | n seed | DDCL Ensemble | Standard Ensemble | Thành viên TB | Hàng test đã có trong train | P(DDCL ≥ Std) |", "|---|---|---|---|---|---|---|---|"]
for _, r in out.iterrows():
    f = lambda v, s=None: "" if pd.isna(v) else (f"{v:.2f}" + (f" ± {s:.2f}" if s is not None and not pd.isna(s) else ""))
    L.append(f"| {r.dataset} | {r.protocol} | {int(r.n)} | {f(r.ddcl, r.get('ddcl_sd'))} | {f(r['std'], r.get('std_sd'))} | {f(r.get('member'))} | {f(r.get('seen'))} | {f(r.get('ddcl_ge_std'))} |")
(G / "e7_group_pipeline_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
