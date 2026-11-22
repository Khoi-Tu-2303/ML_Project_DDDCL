"""Toy example for the SMOTE slides: one pooled quantile, 5 samples of class A (minority) and 7 of class B.

Runs imblearn's SMOTE exactly as the authors call it (sampling_strategy='minority', k_neighbors=3) and
recovers, for each synthetic point, its base sample, the neighbour it was interpolated towards and u.
The numbers are copied by hand into the TikZ figure (sections/05_analysis.tex, frames NN5a--NN5c).
Output: outputs/smote_illustration/s3_toy_example.md
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "smote_illustration"; OUT.mkdir(parents=True, exist_ok=True)
A = {"a1": (0.6, 0.8), "a2": (1.5, 1.5), "a3": (2.3, 0.7), "a4": (1.0, 2.4), "a5": (2.0, 2.2)}
B = {"b1": (2.9, 1.5), "b2": (3.5, 2.4), "b3": (3.0, 3.2), "b4": (2.0, 3.3), "b5": (3.6, 0.9), "b6": (1.2, 3.4), "b7": (2.6, 2.7)}
names = list(A) + list(B)
X = pd.DataFrame([*A.values(), *B.values()], columns=["x1", "x2"])
y = pd.Series(["A"] * len(A) + ["B"] * len(B)).astype("category")
XA = np.array(list(A.values()))
nn = NearestNeighbors(n_neighbors=4).fit(XA)               # k + 1: the point itself is its own first neighbour
_, ind = nn.kneighbors(XA)
knn = {list(A)[i]: [list(A)[j] for j in ind[i][1:]] for i in range(len(A))}
chosen = None
for seed in range(500):
    Xr, yr = SMOTE(sampling_strategy="minority", k_neighbors=3, random_state=seed).fit_resample(X, y)
    syn = Xr.iloc[len(X):].to_numpy()
    info = []
    for s in syn:
        found = None
        for ai in A:
            for nb in knn[ai]:
                a, b = np.array(A[ai]), np.array(A[nb]); d = b - a
                u = float(((s - a) @ d) / (d @ d))
                if 0.2 < u < 0.8 and np.linalg.norm(s - a - u * d) < 1e-9 and found is None:
                    found = (ai, nb, u, tuple(np.round(s, 3)))   # the segment a--nb is what matters; direction is not observable
        if found: info.append(found)
    pairs = {frozenset(i[:2]) for i in info}
    if len(syn) == 2 and len(info) == 2 and len(pairs) == 2 and len({i[0] for i in info} | {i[1] for i in info}) == 4:
        chosen = (seed, info); break
seed, info = chosen
L = ["# S3 - Ví dụ nhỏ cho hình SMOTE", "",
     f"Một quantile gộp: lớp A = {A} (thiểu số, 5 mẫu), lớp B = {B} (7 mẫu). `SMOTE(sampling_strategy='minority', k_neighbors=3, random_state={seed})`.", "",
     f"3 láng giềng gần nhất của mỗi mẫu lớp A (trong lớp A): {json.dumps(knn)}", "",
     "| mẫu tổng hợp | mẫu gốc | láng giềng | u | toạ độ |", "|---|---|---|---|---|"]
for k, (ai, nb, u, c) in enumerate(info, 1):
    L.append(f"| s{k} | {ai} | {nb} | {u:.3f} | {c} |")
L += ["", f"Sau SMOTE: lớp A = {len(A) + len(info)}, lớp B = {len(B)} (cân bằng với lớp đông nhất)."]
(OUT / "s3_toy_example.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
