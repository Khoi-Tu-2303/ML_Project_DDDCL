"""Class mixing inside the authors' training batches, for each data ordering their code produces.

purity(batch) = share of the most frequent class in the batch; 1.0 = single-class batch.
Reported: mean purity over batches and the purity expected from i.i.d. shuffling.
Order inside the pool is what model.fit sees for the non-SPL path (tf.data, no shuffle);
the validation/test rows are removed at random, which does not change the order of the rest.
"""
import os, sys, io, contextlib
os.environ["MPLBACKEND"] = "Agg"; os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
AUTHOR = Path(__file__).resolve().parents[2].parent / "DDCL"; sys.path.insert(0, str(AUTHOR))
import numpy as np, pandas as pd
from dataset import Dataset
from constants import CLASS_COL

def purity(labels, bs=32, drop=True):
    n = len(labels) - (len(labels) % bs if drop else 0)
    out = []
    for i in range(0, n, bs):
        b = labels[i:i + bs]
        out.append(pd.Series(b).value_counts(normalize=True).iloc[0])
    return float(np.mean(out))

rng = np.random.default_rng(0)
print(f"{'dataset':26}{'NoCL(class-sorted)':>20}{'Density':>10}{'Point':>8}{'shuffled iid':>14}")
for name in ["Haberman", "Pima Indians Diabetes", "Liver Disorder", "New-Thyroid", "Cancer", "Clean1", "Banknote"]:
    res = {}
    for kind in ["nocl", "density", "point"]:
        vals = []
        for rep in range(10):
            np.random.seed(rep)
            with contextlib.redirect_stdout(io.StringIO()):
                d = Dataset(str(AUTHOR / "RealData/ecols" / f"{name}.csv"), CLASS_COL)
                pool = pd.concat(d.all_data, ignore_index=True) if kind == "nocl" else d.prepare_curriculum(True, kind == "point")
            val = pool.sample(frac=0.2); tr = pool.drop(val.index); te = tr.sample(frac=0.1); tr = tr.drop(te.index)
            vals.append(purity(tr[CLASS_COL].to_numpy()))
        res[kind] = np.mean(vals)
    lab = pd.read_csv(AUTHOR / "RealData/ecols" / f"{name}.csv")[CLASS_COL].to_numpy()
    iid = np.mean([purity(rng.permutation(lab)[: int(len(lab) * 0.72)]) for _ in range(50)])
    print(f"{name:26}{res['nocl']:20.3f}{res['density']:10.3f}{res['point']:8.3f}{iid:14.3f}")
