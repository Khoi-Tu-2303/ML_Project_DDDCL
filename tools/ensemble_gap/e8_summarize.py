"""Tổng hợp E8: tác động của khởi tạo độc lập và validation split độc lập lên DDCL Ensemble (so sánh ghép cặp theo seed).

Cơ sở S = kết quả E7 (khởi tạo chung, split chung), cùng seed 0..9. Đầu ra: outputs/ensemble_gap/e8_summary.csv/.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "ensemble_gap"
DSS = ["haberman", "liver", "pima", "new_thyroid"]


def load(cond, cell):
    recs = []
    if cell == "S":
        for p in (G / "e7_group_pipeline" / cond).glob("*_s*.json"):
            r = json.loads(p.read_text(encoding="utf-8")); r["cell"] = "S"; recs.append(r)
    else:
        for p in (G / "e8_init_independence" / f"{cond}_{cell}").glob("*_s*.json"):
            recs.append(json.loads(p.read_text(encoding="utf-8")))
    d = pd.DataFrame(recs)
    d["gain"] = d.ddcl_ensemble_acc - d.member_mean_acc          # ensemble - thành viên trung bình
    return d


rows, all_d = [], {}
for cond in ("A", "B"):
    for cell in ("S", "I", "V", "IV"):
        all_d[(cond, cell)] = load(cond, cell)
for cond in ("A", "B"):
    for ds in DSS:
        base = all_d[(cond, "S")].query("dataset == @ds").sort_values("seed").set_index("seed")
        for cell in ("S", "I", "V", "IV"):
            x = all_d[(cond, cell)].query("dataset == @ds").sort_values("seed").set_index("seed")
            if x.empty:
                continue
            common = base.index.intersection(x.index)
            diff = (x.loc[common, "ddcl_ensemble_acc"] - base.loc[common, "ddcl_ensemble_acc"]) * 100
            p = float(ttest_rel(x.loc[common, "ddcl_ensemble_acc"], base.loc[common, "ddcl_ensemble_acc"]).pvalue) \
                if cell != "S" and diff.abs().sum() > 0 else np.nan
            rows.append({"condition": cond, "dataset": ds, "cell": cell, "n": len(x),
                         "ddcl": 100 * x.ddcl_ensemble_acc.mean(), "ddcl_sd": 100 * x.ddcl_ensemble_acc.std(ddof=1),
                         "std": 100 * x.standard_ensemble_acc.mean(),
                         "member_mean": 100 * x.member_mean_acc.mean(), "gain_vs_member": 100 * x.gain.mean(),
                         "disagree": x.ddcl_disagreement.mean(), "diff_vs_S": diff.mean() if cell != "S" else 0.0,
                         "p_paired_vs_S": p})
out = pd.DataFrame(rows)
out.to_csv(G / "e8_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(3).to_string(index=False))

names = {"S": "S: init chung, split chung (E7)", "I": "I: init độc lập, split chung", "V": "V: init chung, split độc lập",
         "IV": "IV: init độc lập, split độc lập (như tác giả)"}
L = ["# E8 - Khởi tạo độc lập giữa các thành viên", ""]
for cond, title in (("A", "A: file train của tác giả"), ("B", "B: train tách rời (phần bù đúng)")):
    L += [f"## Điều kiện {title}", "",
          "| Tập | Ô | n | DDCL Ensemble | Thành viên TB | Ensemble − thành viên | Bất đồng | Δ so với S (điểm) | p (ghép cặp) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in out[out.condition == cond].iterrows():
        pv = "" if pd.isna(r.p_paired_vs_S) else f"{r.p_paired_vs_S:.3f}"
        L.append(f"| {r.dataset} | {names[r.cell]} | {int(r.n)} | {r.ddcl:.2f} ± {r.ddcl_sd:.2f} | {r.member_mean:.2f} | "
                 f"{r.gain_vs_member:+.2f} | {r.disagree:.3f} | {r.diff_vs_S:+.2f} | {pv} |")
    L.append("")
(G / "e8_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
