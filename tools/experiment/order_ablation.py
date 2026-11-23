"""E9: does the class-sorted, un-shuffled data order of the authors' No Curriculum branch matter?

Authors' code unmodified (TF 2.17 / Keras 3.4), non-SPL path of `experiments_neural_network`,
replicated line by line (same as author_ablation.py). Only the input pipeline changes, per arm.
Every arm of one run shares seed, split, init and normalizer statistics, so arms are paired.

Arms (all strategy NO_CL, pool = pd.concat(all_data), i.e. class-sorted):
  verbatim    : from_tensor_slices -> batch(32, drop_remainder=True)            (authors' code)
  shuf_drop   : .shuffle(n, reshuffle_each_iteration=True) -> batch(32, drop_remainder=True)
  sorted_keep : sorted order, batch(32, drop_remainder=False)                    (only tail-drop removed)
  shuf_keep   : shuffle each epoch, batch(32, drop_remainder=False)              (both removed)

Contrasts: shuf_drop - verbatim = effect of batch composition (tail dropped is random vs the last class);
           sorted_keep - verbatim = effect of tail drop alone; shuf_keep - verbatim = both.
Recorded: test accuracy, per-class recall, final train loss, class purity of the batches of one epoch.

Usage: python order_ablation.py <out_dir> <Dataset> <runs> [first_run]
"""
import os, sys, json, random, time, io, contextlib
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("MPLBACKEND", "Agg")
AUTHOR = Path(__file__).resolve().parents[2].parent / "DDCL"
sys.path.insert(0, str(AUTHOR))
out_root, ds_name, runs = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
first = int(sys.argv[4]) if len(sys.argv) > 4 else 1
work = out_root / "_work" / f"order_{ds_name.replace(' ', '_')}"; work.mkdir(parents=True, exist_ok=True); os.chdir(work)
import numpy as np, pandas as pd, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
import curriculum_lib as cl
from dataset import Dataset
from constants import CLASS_COL

out_dir = out_root / ds_name.replace(" ", "_"); out_dir.mkdir(parents=True, exist_ok=True)
csv = AUTHOR / "RealData/ecols" / f"{ds_name}.csv"
hp_name = ds_name.replace(" ", "_")
ARMS = {"verbatim": (False, True), "shuf_drop": (True, True), "sorted_keep": (False, False), "shuf_keep": (True, False)}


def purity_of_epoch(ds):
    out = []
    for _, y in ds:
        y = y.numpy()
        out.append(np.bincount(y.astype(int)).max() / len(y))
    return float(np.mean(out))


for run in range(first, first + runs):
    target = out_dir / f"run_{run:02d}.json"
    if target.exists():
        continue
    seed = 70000 + run
    rec = dict(dataset=ds_name, run=run, seed=seed, arms={})
    for arm, (shuf, drop) in ARMS.items():
        random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            dset = Dataset(str(csv), CLASS_COL)
            train_dataset = pd.concat(dset.all_data, ignore_index=True)
            class_labels = sorted(train_dataset[CLASS_COL].unique())
            output_dimension = 1 if len(class_labels) == 2 else len(class_labels)
            validation_df = train_dataset.sample(frac=0.2)
            training_df = train_dataset.drop(validation_df.index)
            test_data = training_df.sample(frac=0.1)
            training_df = training_df.drop(test_data.index)
            test_data.reset_index(drop=True, inplace=True)
            n_drop = len(training_df) % 32
            tr = cl.dataframe_to_tf_dataset(training_df, CLASS_COL)
            va = cl.dataframe_to_tf_dataset(validation_df, CLASS_COL)
            if shuf:
                tr = tr.shuffle(len(training_df), seed=seed, reshuffle_each_iteration=True)
            tr_verbatim = cl.dataframe_to_tf_dataset(training_df, CLASS_COL).batch(32, drop_remainder=True)
            tr = tr.batch(32, drop_remainder=drop)
            va = va.batch(32, drop_remainder=True)
            # normalizer statistics are adapted on the authors' own (sorted, tail-dropped) pipeline in every arm,
            # so the arms differ only in what model.fit sees (Keras' adapt cannot take a ragged last batch)
            nn_inputs, nn_features = cl.dataset_nn_prepare(training_df.drop(CLASS_COL, axis="columns"), tr_verbatim)
            hp = next(p for p in cl.hyperparameter_values if p["Dataset"] == hp_name)
            model = cl.dataset_create_model(nn_inputs, nn_features, output_dimension, hp)
            pur = purity_of_epoch(tr)
            model, _, train_loss = cl.dataset_nn_train(model, tr, va, 200, False, 32, training_df)
            metrics, pred = cl.dataset_nn_predict(model, test_data, CLASS_COL, class_labels)
        y = pred[CLASS_COL].to_numpy(); yhat = pred["prediction"].to_numpy().astype(int)
        ok = (y == yhat)
        rec["arms"][arm] = dict(
            acc=float(ok.mean()), final_train_loss=float(train_loss[-1]), purity=pur, n_train=int(len(training_df)),
            n_test=int(len(y)), n_dropped=int(n_drop if drop else 0),
            recall={str(c): float(ok[y == c].mean()) if (y == c).any() else None for c in class_labels},
            seconds=time.time() - t0)
    target.write_text(json.dumps(rec), encoding="utf-8")
    print(ds_name, run, {a: round(v["acc"], 4) for a, v in rec["arms"].items()}, flush=True)
