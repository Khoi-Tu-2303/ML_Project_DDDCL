"""E4 - Mô phỏng cơ chế tạo file ensemble cho cả 6 tập của Table 3.

E1 cho thấy file của tác giả khớp giả thuyết H_indep: test (n = ~10% N) và train (N - n hàng) được rút ĐỘC LẬP từ
dữ liệu đầy đủ, nên khoảng (N - n)/N ~ 90% hàng test cũng nằm trong train. Repo không có file ensemble cho
Breast Cancer (D) và Cancer, nên ta mô phỏng cách tạo đó (1000 lần) và so với cách tách đúng (train = full - test):

  * phân phối tỷ lệ chồng lấn;
  * accuracy của bộ "tra bảng" 1-NN (không học gì) - cận dưới thô cho một mô hình ghi nhớ được tập train;
  * xác suất 1-NN đạt >= số của paper ở Table 3 (DDCL Ensemble).

Chạy: ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/ensemble_file_construction_sim.py
Kết quả: outputs/ensemble_gap/e4_construction_sim.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT.parent / "DDCL" / "RealData" / "ecols"
OUT = ROOT / "outputs" / "ensemble_gap"
# tên file ecols, n_test dùng trong file tác giả (nếu có; nếu không: round(0.1 N)), paper Std, paper DDCL
DATASETS = [
    ("Breast Cancer Diagnostic", None, 100.000, 100.000),
    ("Cancer", None, 100.000, 100.000),
    ("Haberman", 31, 90.323, 96.774),
    ("Liver Disorder", 34, 85.294, 97.059),
    ("Pima Indians Diabetes", 77, 87.013, 88.312),
    ("New-Thyroid", 22, 95.455, 100.000),
]
DRAWS = 1000


def nn1(Xtr, ytr, Xte):
    lo, hi = Xtr.min(0), Xtr.max(0)
    sc = np.where(hi > lo, hi - lo, 1.0)
    return KNeighborsClassifier(n_neighbors=1).fit((Xtr - lo) / sc, ytr).predict((Xte - lo) / sc)


def main() -> None:
    rng = np.random.default_rng(2026)
    recs = []
    for name, n_test, p_std, p_ddcl in DATASETS:
        df = pd.read_csv(AUTHOR / f"{name}.csv")
        X, y = df.drop(columns="class").to_numpy(float), df["class"].to_numpy()
        N = len(df)
        n = n_test or int(round(0.1 * N))
        keys = [tuple(r) for r in np.round(X, 6).tolist()]
        out = {"indep": [], "holdout": [], "overlap": []}
        for _ in range(DRAWS):
            te = rng.choice(N, n, replace=False)
            tr_indep = rng.choice(N, N - n, replace=False)          # H_indep: rút độc lập
            tr_hold = np.setdiff1d(np.arange(N), te)                 # tách đúng
            trk = {keys[i] for i in tr_indep}
            out["overlap"].append(np.mean([keys[i] in trk for i in te]))
            out["indep"].append(np.mean(nn1(X[tr_indep], y[tr_indep], X[te]) == y[te]))
            out["holdout"].append(np.mean(nn1(X[tr_hold], y[tr_hold], X[te]) == y[te]))
        a, h, o = (np.array(out[k]) for k in ("indep", "holdout", "overlap"))
        recs.append({
            "dataset": name, "N": N, "n_test": n, "has_author_file": n_test is not None,
            "overlap_mean": o.mean(), "overlap_p05": np.quantile(o, .05), "overlap_p95": np.quantile(o, .95),
            "nn1_indep_mean": a.mean(), "nn1_indep_p05": np.quantile(a, .05), "nn1_indep_p95": np.quantile(a, .95),
            "nn1_holdout_mean": h.mean(), "nn1_holdout_p05": np.quantile(h, .05), "nn1_holdout_p95": np.quantile(h, .95),
            "paper_ddcl": p_ddcl, "paper_std": p_std,
            "P_nn1_ge_paper_ddcl_indep": float(np.mean(a * 100 >= p_ddcl - 1e-3)),
            "P_nn1_ge_paper_ddcl_holdout": float(np.mean(h * 100 >= p_ddcl - 1e-3)),
        })
        r = recs[-1]
        print(f"{name:26s} overlap={r['overlap_mean']:.3f}  1NN indep={100*r['nn1_indep_mean']:.1f} "
              f"[{100*r['nn1_indep_p05']:.1f},{100*r['nn1_indep_p95']:.1f}]  holdout={100*r['nn1_holdout_mean']:.1f} "
              f"[{100*r['nn1_holdout_p05']:.1f},{100*r['nn1_holdout_p95']:.1f}]  paper DDCL={p_ddcl}  "
              f"P(>=paper): indep={r['P_nn1_ge_paper_ddcl_indep']:.3f} holdout={r['P_nn1_ge_paper_ddcl_holdout']:.3f}")
    pd.DataFrame(recs).to_csv(OUT / "e4_construction_sim.csv", index=False)


if __name__ == "__main__":
    main()
