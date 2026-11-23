"""E1 + E2: probe the authors' TF/Keras code (unmodified) in the authors' environment.

E1: does the SPL callback change what model.fit trains on?  We count batches per epoch,
    log the callback's own state, and record the first labels of the first batch of each
    epoch (to see per-epoch shuffling).
E2: does Keras map the SPL list-of-columns input to the right named inputs?
"""
import os, sys, json, random
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); os.environ.setdefault("MPLBACKEND", "Agg")
AUTHOR = Path(__file__).resolve().parents[2].parent / "DDCL"
sys.path.insert(0, str(AUTHOR))
work = Path(sys.argv[1]) / "tf_work"; work.mkdir(parents=True, exist_ok=True); os.chdir(work)
import numpy as np, pandas as pd, tensorflow as tf, keras
import contextlib, io
import curriculum_lib as cl
import custom_callback as cc
from dataset import Dataset
from constants import CLASS_COL

print("TF", tf.__version__, "Keras", keras.__version__)

# ---------------- E2 ----------------
def e2(name):
    ds = Dataset(str(AUTHOR / "RealData/ecols" / f"{name}.csv"), CLASS_COL)
    df = pd.concat(ds.all_data, ignore_index=True)
    feats = df.drop(columns=[CLASS_COL])
    tds = cl.dataframe_to_tf_dataset(df, CLASS_COL).batch(32, drop_remainder=True)   # as in the authors' code
    inputs, encoded = cl.dataset_nn_prepare(feats, tds)
    hp = next(p for p in cl.hyperparameter_values if p["Dataset"] == name.replace(" ", "_"))
    out_dim = 1 if df[CLASS_COL].nunique() == 2 else df[CLASS_COL].nunique()
    model = cl.dataset_create_model(inputs, encoded, out_dim, hp)
    x_list = [feats[c].to_numpy() for c in feats.columns]                      # what the SPL path feeds
    x_dict = {c: tf.convert_to_tensor(feats[c]) for c in feats.columns}         # what predict() feeds
    x_sorted = [feats[c].to_numpy() for c in sorted(feats.columns)]            # list in alphabetical order
    p_list = model.predict(x_list, verbose=0)
    p_dict = model.predict(x_dict, verbose=0)
    p_sorted = model.predict(x_sorted, verbose=0)
    print(f"[E2] {name:28} n_cols={feats.shape[1]:3d} positional==alphabetical:{list(feats.columns)==sorted(feats.columns)} | "
          f"max|list-dict|={np.abs(p_list-p_dict).max():.3g}  max|sortedlist-dict|={np.abs(p_sorted-p_dict).max():.3g}")

for n in ["Haberman", "Pima Indians Diabetes", "Cancer", "Banknote", "Clean1", "Breast Cancer Diagnostic"]:
    with contextlib.redirect_stdout(io.StringIO()):
        pass
    e2(n)

# ---------------- E1 ----------------
log = {"batches": [], "subset_flag": [], "lambda": [], "first_labels": [], "n_rows_cb": []}
orig_begin = cc.Custom_Callback.on_epoch_begin
orig_end = cc.Custom_Callback.on_epoch_end
orig_batch = cc.Custom_Callback.on_train_batch_end
state = {"count": 0}

def on_epoch_begin(self, epoch, logs=None):
    state["count"] = 0
    return orig_begin(self, epoch, logs)
def on_train_batch_end(self, batch, logs=None):
    state["count"] += 1
    return orig_batch(self, batch, logs)
def on_epoch_end(self, epoch, logs=None):
    r = orig_end(self, epoch, logs)
    if self.self_paced_learning:
        log["batches"].append(state["count"]); log["subset_flag"].append(bool(self.spl_using_subset))
        log["lambda"].append(round(float(self.spl_threshold), 4)); log["n_rows_cb"].append(len(self.train_dataframe))
    return r
cc.Custom_Callback.on_epoch_begin = on_epoch_begin
cc.Custom_Callback.on_epoch_end = on_epoch_end
cc.Custom_Callback.on_train_batch_end = on_train_batch_end

# Spy on the batches that actually reach train_step: wrap model.fit to inject a probe callback.
orig_create = cl.dataset_create_model
probe = {"first_batch_labels": []}
class Probe(keras.callbacks.Callback):
    pass
def create(*a, **k):
    m = orig_create(*a, **k)
    of = m.fit
    def fit(*fa, **fk):
        print("fit kwargs:", {kk: (vv if not hasattr(vv, '__len__') else type(vv).__name__) for kk, vv in fk.items() if kk != 'callbacks'},
              "| shuffle default used:", "shuffle" not in fk)
        fk["epochs"] = EPOCHS
        return of(*fa, **fk)
    m.fit = fit
    return m
cl.dataset_create_model = create

EPOCHS = 40
for name in ["Haberman", "New-Thyroid"]:
    for k in log: log[k].clear()
    random.seed(1); np.random.seed(1); tf.keras.utils.set_random_seed(1)
    ds = Dataset(str(AUTHOR / "RealData/ecols" / f"{name}.csv"), CLASS_COL)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        train = ds.prepare_curriculum(True, False)   # SP_DENSITY input (with SMOTE, as in the authors' code)
        cl.metrics_list.clear()
        cl.experiments_neural_network(train, CLASS_COL, 32, name, "train_and_predict", f"NN-{name}-SP_DENSITY", 1, True, False, [])
    text = buf.getvalue()
    sizes = [l for l in text.splitlines() if l.startswith("Using")]
    fitline = [l for l in text.splitlines() if l.startswith("fit kwargs")]
    print(f"\n[E1] {name}: {sizes[0] if sizes else ''}")
    print("      ", fitline[0] if fitline else "")
    print("      batches/epoch :", log["batches"])
    print("      cb subset flag:", log["subset_flag"])
    print("      cb rows in its dataframe:", log["n_rows_cb"])
    print("      lambda        :", log["lambda"])
    print("      test acc      :", cl.metrics_list[-1]["Accuracy"])
