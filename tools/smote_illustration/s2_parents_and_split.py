"""Where do the synthetic rows of the authors' SMOTE go, and what are they made of?

Runs the authors' Dataset.divide_by_quantile(oversample=True) unmodified except that
imblearn's SMOTE is wrapped to (a) strip a bookkeeping column `rid` before the real call,
(b) tag each output row (is_synth) and (c) recover the two real parents of each synthetic row
(synthetic = a + u (b - a), u in [0, 1], found by projection).
Then it reproduces the authors' split (single-model mode): val = sample(frac=0.2) of the pool,
test = sample(frac=0.1) of the rest (curriculum_lib.py:238-247) and reports, over repeated runs:
  * share of test rows that are synthetic
  * share of synthetic test rows whose two parents are both in the training part
  * share of synthetic training rows with >= 1 parent in the test part (test information in train)
Output: outputs/smote_illustration/s2_parents_and_split.csv / .md
"""
import io, os, sys, contextlib
os.environ["MPLBACKEND"] = "Agg"; os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT.parent / "DDCL"; sys.path.insert(0, str(AUTHOR))
import numpy as np, pandas as pd
import dataset as ds_mod
from imblearn.over_sampling import SMOTE as RealSMOTE
from constants import CLASS_COL

OUT = ROOT / "outputs" / "smote_illustration"; OUT.mkdir(parents=True, exist_ok=True)
FEATURE_COLS_SEEN = {}

class RecordingSMOTE:
    def __init__(self, **kw): self.real = RealSMOTE(**kw)
    def fit_resample(self, X, y):
        rid = X["rid"].to_numpy()
        Xf = X.drop(columns=["rid"])
        FEATURE_COLS_SEEN["cols"] = list(Xf.columns)
        Xr, yr = self.real.fit_resample(Xf, y)
        n = len(Xf); A = Xf.to_numpy(float); S = Xr.to_numpy(float)
        # imblearn casts the interpolated values back to each column's dtype: integer columns are truncated.
        is_int = np.array([np.issubdtype(t, np.integer) for t in Xf.dtypes])
        dc = list(Xf.columns).index("dist_centroid")           # float column, never truncated -> gives u directly
        yv = np.asarray(y); is_s = np.zeros(len(Xr), bool); is_s[n:] = True
        pa = np.full(len(Xr), -1); pb = np.full(len(Xr), -1); res = np.zeros(len(Xr)); amb = np.zeros(len(Xr), int)
        for t in range(n, len(Xr)):
            cls = np.asarray(yr)[t]
            idx = np.where(yv == cls)[0]
            hits = []
            for ii in idx:
                for jj in idx:
                    if ii == jj: continue
                    den = A[jj, dc] - A[ii, dc]
                    if den == 0: continue
                    u = (S[t, dc] - A[ii, dc]) / den
                    if not (-1e-9 <= u <= 1 + 1e-9): continue
                    pred = A[ii] + u * (A[jj] - A[ii])
                    pred = np.where(is_int, np.floor(pred + 1e-9), pred)
                    if np.allclose(pred, S[t], atol=1e-8): hits.append((ii, jj))
            if hits:
                pa[t], pb[t] = rid[hits[0][0]], rid[hits[0][1]]; amb[t] = len(hits)
            else:
                res[t] = 1.0                                   # parents not recovered
        Xr = Xr.copy(); Xr["rid"] = np.concatenate([rid, np.full(len(Xr) - n, -1)])
        Xr["is_synth"] = is_s; Xr["pa"] = pa; Xr["pb"] = pb; Xr["parent_resid"] = res; Xr["n_parent_pairs"] = amb
        return Xr, yr

ds_mod.SMOTE = RecordingSMOTE
NAMES = {"haberman": "Haberman", "liver": "Liver Disorder", "pima": "Pima Indians Diabetes", "cancer": "Cancer"}
REPS = 30
rows = []
for key, name in NAMES.items():
    d = ds_mod.Dataset(str(AUTHOR / "RealData/ecols" / f"{name}.csv"), CLASS_COL)
    with contextlib.redirect_stdout(io.StringIO()):
        d.calculate_centroids(); d.determine_quantiles(); d.assign_quantiles()
    base = 0
    for g in d.all_data:
        g["rid"] = np.arange(base, base + len(g)); base += len(g)
    stats = []
    max_resid = 0.0
    for rep in range(REPS):
        with contextlib.redirect_stdout(io.StringIO()):
            pool = d.divide_by_quantile(True, False)
        for c in ("is_synth", "pa", "pb", "parent_resid"):
            if c not in pool: pool[c] = 0 if c != "pa" and c != "pb" else -1
        pool["is_synth"] = pool["is_synth"].astype("boolean").fillna(False).astype(bool)
        pool["pa"] = pool["pa"].fillna(-1).astype(int); pool["pb"] = pool["pb"].fillna(-1).astype(int)
        max_resid += float(pool["parent_resid"].fillna(0).sum())      # counts synthetic rows whose parents were not recovered
        val = pool.sample(frac=0.2); train = pool.drop(val.index)
        test = train.sample(frac=0.1); train = train.drop(test.index)
        test_rids, train_rids = set(test.rid[test.rid >= 0]), set(train.rid[train.rid >= 0])
        st, sr = test[test.is_synth], train[train.is_synth]
        both_tr = np.mean([(a in train_rids) and (b in train_rids) for a, b in zip(st.pa, st.pb)]) if len(st) else np.nan
        leak = np.mean([(a in test_rids) or (b in test_rids) for a, b in zip(sr.pa, sr.pb)]) if len(sr) else np.nan
        stats.append({"pool": len(pool), "synth": int(pool.is_synth.sum()), "test_n": len(test), "test_synth": len(st),
                      "test_synth_share": len(st) / len(test), "synth_test_parents_both_train": both_tr,
                      "train_synth": len(sr), "train_synth_with_test_parent": leak})
    s = pd.DataFrame(stats)
    rows.append({"dataset": key, "reps": REPS, "n_real": len(d.data), "synthetic": s.synth.mean(),
                 "test_n": s.test_n.mean(), "test_synth_mean": s.test_synth.mean(),
                 "test_synth_share_%": 100 * s.test_synth_share.mean(),
                 "synth_test_both_parents_in_train_%": 100 * s.synth_test_parents_both_train.mean(),
                 "train_synth_mean": s.train_synth.mean(),
                 "train_synth_with_parent_in_test_%": 100 * s.train_synth_with_test_parent.mean(),
                 "max_parent_resid": max_resid, "smote_input_cols": ",".join(FEATURE_COLS_SEEN.get("cols", []))[-80:]})
out = pd.DataFrame(rows); out.to_csv(OUT / "s2_parents_and_split.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.drop(columns=["smote_input_cols"]).round(3).to_string(index=False))
print(out.smote_input_cols.iloc[-1])
L = ["# S2 - Mẫu tổng hợp của SMOTE (code tác giả) trong chia train / val / test", "",
     f"{REPS} lần chạy toàn bộ SMOTE + chia (val = 20% pool, test = 10% phần còn lại, như `curriculum_lib.py:238-247`).", "",
     "| Tập | Dòng thật | Mẫu tổng hợp | Test (dòng) | Test là tổng hợp | % test là tổng hợp | % mẫu tổng hợp trong test có cả 2 cha mẹ trong train | % mẫu tổng hợp trong train có ≥1 cha mẹ trong test |",
     "|---|---|---|---|---|---|---|---|"]
for _, r in out.iterrows():
    L.append(f"| {r.dataset} | {r.n_real} | {r.synthetic:.1f} | {r.test_n:.1f} | {r.test_synth_mean:.2f} | {r['test_synth_share_%']:.1f} | "
             f"{r['synth_test_both_parents_in_train_%']:.1f} | {r['train_synth_with_parent_in_test_%']:.1f} |")
L += ["", f"Mẫu tổng hợp không khôi phục được cặp cha mẹ (cộng qua mọi lần chạy): {int(out.max_parent_resid.sum())}. "
          "0 nghĩa là mọi mẫu tổng hợp khớp một nội suy a + u(b − a) giữa hai mẫu thật cùng lớp, trong đó cột nguyên bị cắt về số nguyên (imblearn ép về dtype của cột)."]
(OUT / "s2_parents_and_split.md").write_text("\n".join(L) + "\n", encoding="utf-8")
