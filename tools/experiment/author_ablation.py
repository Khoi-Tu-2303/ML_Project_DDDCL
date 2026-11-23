"""E5/E6: one-factor ablations on the authors' unmodified library code (TF 2.17 / Keras 3.4).

The body of `curriculum_lib.experiments_neural_network` (train_and_predict, non-ensemble path)
is replicated line by line so that the sampled test rows can be kept; nothing in the
algorithm changes. Extra bookkeeping per run:
  * which test rows are SMOTE-synthetic (feature vector absent from the source CSV),
  * accuracy on real vs synthetic test rows, per-class recall, class mix of the test set.

Usage: python author_ablation.py <out_dir> <Dataset> <STRATEGY> <smote:on|off> <runs> [first_run]
STRATEGY in NO_CL, SELF_PACED, SP_DENSITY, CL_DENSITY
"""
import os, sys, json, random, time, io, contextlib
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("MPLBACKEND", "Agg")
AUTHOR = Path(__file__).resolve().parents[2].parent / "DDCL"
sys.path.insert(0, str(AUTHOR))
out_root, ds_name, strat, smote_flag, runs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
first = int(sys.argv[6]) if len(sys.argv) > 6 else 1
work = out_root / "_work" / f"{ds_name}_{strat}_{smote_flag}"; work.mkdir(parents=True, exist_ok=True); os.chdir(work)
import numpy as np, pandas as pd, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(1)
import curriculum_lib as cl
from dataset import Dataset
from constants import CLASS_COL

out_dir = out_root / ds_name.replace(" ", "_") / f"{strat}_smote-{smote_flag}"; out_dir.mkdir(parents=True, exist_ok=True)
csv = AUTHOR / "RealData/ecols" / f"{ds_name}.csv"
src = pd.read_csv(csv)
feat_cols = [c for c in src.columns if c != CLASS_COL]
orig_keys = set(map(tuple, np.round(src[feat_cols].to_numpy(float), 9)))
hp_name = ds_name.replace(" ", "_")
SID = {"NO_CL": 0, "CL_DENSITY": 1, "SELF_PACED": 3, "SP_DENSITY": 4}[strat]

for run in range(first, first + runs):
    target = out_dir / f"run_{run:02d}.json"
    if target.exists():
        continue
    seed = 50000 + SID * 1000 + run          # same seed for smote on/off -> paired comparison
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        dset = Dataset(str(csv), CLASS_COL)
        if strat in ("NO_CL", "SELF_PACED"):
            train_dataset = pd.concat(dset.all_data, ignore_index=True)
        else:
            train_dataset = dset.prepare_curriculum(smote_flag == "on", False)
        spl = strat in ("SELF_PACED", "SP_DENSITY")
        class_labels = sorted(train_dataset[CLASS_COL].unique())
        output_dimension = 1 if len(class_labels) == 2 else len(class_labels)
        # ---- verbatim logic of experiments_neural_network (train_and_predict, not ensemble) ----
        validation_df = train_dataset.sample(frac=0.2)
        training_df = train_dataset.drop(validation_df.index)
        test_data = training_df.sample(frac=0.1)
        training_df = training_df.drop(test_data.index)
        test_data.reset_index(drop=True, inplace=True)
        n_drop = len(training_df) % 32
        tail_labels = training_df[CLASS_COL].iloc[len(training_df) - n_drop:].tolist() if n_drop else []
        training_dataset = cl.dataframe_to_tf_dataset(training_df, CLASS_COL)
        validation_dataset = cl.dataframe_to_tf_dataset(validation_df, CLASS_COL)
        training_dataset = training_dataset.batch(32, drop_remainder=True)
        validation_dataset = validation_dataset.batch(32, drop_remainder=True)
        nn_inputs, nn_features = cl.dataset_nn_prepare(training_df.drop(CLASS_COL, axis="columns"), training_dataset)
        if spl:
            training_dataset = training_df
            training_df.reset_index(drop=True, inplace=True)
            features_array = training_dataset.drop(CLASS_COL, axis="columns").to_numpy()
            num_columns = len(training_dataset.columns) - 1
            features_array = np.split(features_array, num_columns, axis=1)
            for i in range(len(features_array)):
                features_array[i] = np.concatenate(features_array[i])
            labels_array = training_dataset[CLASS_COL].to_numpy()
            training_dataset = [features_array, labels_array]
        hp = next(p for p in cl.hyperparameter_values if p["Dataset"] == hp_name)
        model = cl.dataset_create_model(nn_inputs, nn_features, output_dimension, hp)
        model, _, train_loss = cl.dataset_nn_train(model, training_dataset, validation_dataset, 200, spl, 32, training_df)
        test_keys = list(map(tuple, np.round(test_data[feat_cols].to_numpy(float), 9)))
        is_syn = np.array([k not in orig_keys for k in test_keys])
        metrics, pred = cl.dataset_nn_predict(model, test_data, CLASS_COL, class_labels)
    y = pred[CLASS_COL].to_numpy(); yhat = pred["prediction"].to_numpy().astype(int)
    correct = (y == yhat)
    rec = {str(c): float(correct[y == c].mean()) if (y == c).any() else None for c in class_labels}
    record = dict(dataset=ds_name, strategy=strat, smote=smote_flag, run=run, seed=seed,
                  n_pool=len(train_dataset), n_pool_syn=int(sum(k not in orig_keys for k in map(tuple, np.round(train_dataset[feat_cols].to_numpy(float), 9)))),
                  n_train=int(len(training_df)), n_test=int(len(y)), n_test_syn=int(is_syn.sum()),
                  acc=float(correct.mean()), acc_real=float(correct[~is_syn].mean()),
                  acc_syn=float(correct[is_syn].mean()) if is_syn.any() else None,
                  per_class_recall=rec, test_class_counts={str(c): int((y == c).sum()) for c in class_labels},
                  n_dropped_each_epoch=n_drop if not spl else 0, dropped_tail_labels=tail_labels if not spl else [],
                  final_train_loss=float(train_loss[-1]), author_metric_acc=float(metrics["Accuracy"]),
                  duration=time.time() - t0)
    target.write_text(json.dumps(record), encoding="utf-8")
    print(f"{ds_name} {strat} smote={smote_flag} run {run:02d} acc={record['acc']:.4f} syn_test={record['n_test_syn']}/{record['n_test']} {record['duration']:.1f}s", flush=True)
