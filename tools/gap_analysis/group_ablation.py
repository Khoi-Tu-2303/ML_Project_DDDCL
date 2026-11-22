"""Group-pipeline ablations (official runner, scratch outputs only).

Usage: python group_ablation.py <scratch> <dataset_id> <strategy> <arch: default|author> <epochs> <seed_from> <seed_to>
dataset_id may be 'isolet6238' (= first 6238 rows of the release = UCI isolet1-4, the authors' file).
Writes runs to <scratch>/group_ablation/<dataset>_<arch>_e<epochs>/.  Never writes into outputs/.
"""
import sys, json, hashlib, shutil
from pathlib import Path
import torch
torch.set_num_threads(2)
PROJ = Path(r"c:\Users\dnhup\Work\Courses\HK5\ML\ML_Project_DDDCL")
sys.path.insert(0, str(PROJ / "src"))
import torch.nn as nn
import dddcl.runner as R
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.splits import create_stratified_split, save_split
from dddcl.models.mlp import MLPClassifier

scratch, ds, strat, arch, epochs, s0, s1 = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])

# ---- scratch release: official manifest + an isolet6238 entry (absolute file paths) ----
rel = scratch / "release"; rel.mkdir(parents=True, exist_ok=True)
man = json.loads((PROJ / "hf_release/manifest.json").read_text(encoding="utf-8"))
for k, e in man["datasets"].items():
    e["filename"] = str((PROJ / "hf_release" / e["filename"]).resolve())
sub = rel / "isolet6238.csv"
if not sub.exists():
    lines = (PROJ / "hf_release/data/isolet.csv").read_bytes().split(b"\n")
    sub.write_bytes(b"\n".join(lines[:6239]) + b"\n")
blob = sub.read_bytes()
import csv, io, collections
rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))
e = dict(man["datasets"]["isolet"]); e.update(filename=str(sub.resolve()), sha256=hashlib.sha256(blob).hexdigest(), n_rows=len(rows),
                                          class_counts={k: v for k, v in sorted(collections.Counter(r["label"] for r in rows).items(), key=lambda kv: int(kv[0]))})
man["datasets"]["isolet6238"] = e
(rel / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

# ---- architecture ----
AUTHOR = {  # values from the authors' hyperparameter table (curriculum_lib.py)
    "isolet": ([(512, "relu")], 0.0), "isolet6238": ([(512, "relu")], 0.0),
    "optical_digits": ([(512, "tanh"), (192, "relu"), (160, "tanh"), (480, "relu"), (80, "tanh")], 0.3),
    "haberman": ([(352, "relu"), (512, "tanh"), (16, "relu"), (16, "relu"), (16, "relu")], 0.1),
}
ACT = {"relu": nn.ReLU, "tanh": nn.Tanh}
class LayerwiseMLP(MLPClassifier):
    def __init__(self, input_dim, num_classes, layers, p, seed=None):
        super().__init__(input_dim=input_dim, num_classes=num_classes, hidden_dims=[u for u, _ in layers], dropout_rate=0.0, seed=None)
        st, prev = [], input_dim
        for u, a in layers:
            st += [nn.Linear(prev, u), ACT[a]()]; prev = u
        if p > 0: st.append(nn.Dropout(p))
        st.append(nn.Linear(prev, self.output_dim))
        self.network = nn.Sequential(*st); self.dropout_rate = p; self.reset_parameters(seed=seed)
if arch == "author":
    layers, p = AUTHOR[ds]
    R.create_mlp_model = lambda input_dim, num_classes, hidden_dims=None, dropout_rate=0.0, activation="relu", seed=None: LayerwiseMLP(input_dim, num_classes, layers, p, seed=seed)

# ---- splits (same function + seeds as the official ones) ----
splits = scratch / "splits"
bundle = load_dataset_from_release(rel, ds)
for seed in range(s0, s1 + 1):
    f = splits / "paper_interpretation_clean_v1" / ds / f"seed_{seed}.json"
    if not f.exists():
        save_split(create_stratified_split(bundle, seed), splits)

cfg = {"protocol_id": "paper_interpretation_clean_v1", "epochs": epochs, "batch_size": 32, "optimizer": {"lr": 0.001},
       "tracking": {"mode": "disabled"}}
runs = scratch / "group_ablation" / f"{ds}_{arch}_e{epochs}"
for seed in range(s0, s1 + 1):
    res = R.execute_single_run(cfg, ds, strat, seed, runs_dir=runs, splits_dir=splits, release_dir=rel)
    m = json.loads((runs / f"{ds}_{strat}_s{seed}" / "metrics.json").read_text()) if (runs / f"{ds}_{strat}_s{seed}" / "metrics.json").exists() else {}
    ck = runs / f"{ds}_{strat}_s{seed}" / "checkpoint.pt"
    if ck.exists(): ck.unlink()          # keep scratch small
    print(ds, strat, arch, epochs, seed, res.get("status", "done"), m.get("test_accuracy"), flush=True)
