import json, glob, sys
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(r"c:\Users\dnhup\Work\Courses\HK5\ML\ML_Project_DDDCL")
S = ["NO_CL", "CL_DENSITY", "CL_POINT", "SELF_PACED", "SP_DENSITY", "SP_POINT"]
MAP = dict(zip(S, ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]))
DS = {"Haberman": "haberman", "New-Thyroid": "new_thyroid", "Banknote": "banknote",
      "Breast Cancer Diagnostic": "breast_cancer_diagnostic", "Cancer": "cancer", "Liver Disorder": "liver",
      "Pima Indians Diabetes": "pima", "Clean1": "clean1"}
PAPER = {
 "breast_cancer_diagnostic": [96.232, 96.594, 97.319, 96.304, 96.739, 97.319],
 "cancer": [94.955, 96.852, 96.574, 95.586, 96.204, 96.667],
 "haberman": [65.833, 69.167, 67.222, 64.861, 69.028, 68.056],
 "liver": [69.048, 68.214, 69.524, 68.095, 69.048, 69.762],
 "pima": [71.803, 72.732, 71.803, 70.929, 72.186, 72.350],
 "new_thyroid": [93.137, 95.490, 94.118, 94.902, 96.078, 93.725],
 "isolet": [96.232, 96.283, 96.162, 95.912, 96.121, 96.040],
 "optical_digits": [98.170, 98.235, 98.257, 98.344, 98.355, 98.169],
 "clean1": [91.316, 91.966, 92.393, 92.456, 92.222, 93.846],
 "banknote": [99.879, 99.913, 99.942, 99.939, 99.884, 99.884],
}
grp = pd.read_csv(P / "outputs/r1_summary.csv").set_index(["dataset_id", "strategy"])

rows = []
for root in ["author_rerun", "author_rerun_fixinput"]:
    for ds_dir, did in DS.items():
        for s in S:
            fs = sorted(glob.glob(str(P / "outputs" / root / ds_dir / s / "run_*.json")))
            if not fs:
                continue
            recs = [json.load(open(f)) for f in fs]
            acc = np.array([r["test"]["Accuracy"] * 100 for r in recs])
            rows.append(dict(src=root, ds=did, strat=MAP[s], n=len(acc), author_mean=acc.mean(), author_sd=acc.std(ddof=0),
                             n_train=recs[0]["n_train"], n_test=recs[0]["n_test"]))
A = pd.DataFrame(rows)
A.to_csv(Path(sys.argv[1]) / "author_rerun_summary.csv", index=False)

order = list(MAP.values())
out = []
for did in PAPER:
    for i, s in enumerate(order):
        r = dict(ds=did, strat=s, paper=PAPER[did][i])
        a = A[(A.ds == did) & (A.strat == s) & (A.src == "author_rerun")]
        af = A[(A.ds == did) & (A.strat == s) & (A.src == "author_rerun_fixinput")]
        if len(a): r.update(author=a.author_mean.iloc[0], author_sd=a.author_sd.iloc[0], author_n=a.n.iloc[0], n_test=a.n_test.iloc[0])
        if len(af): r.update(author_fix=af.author_mean.iloc[0], author_fix_n=af.n.iloc[0])
        if (did, s) in grp.index:
            g = grp.loc[(did, s)]
            r.update(group=g.mean_accuracy_pct, group_sd=g.std_accuracy_ddof0)
        out.append(r)
T = pd.DataFrame(out)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(T.round(2).to_string(index=False))
T.to_csv(Path(sys.argv[1]) / "three_way.csv", index=False)
