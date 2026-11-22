"""ISOLET: Keras replica of the authors' No Curriculum pipeline, varying only the data order.

Faithful to DDCL/curriculum_lib.py (commit c72c344) except that the 617 features enter as one
tensor instead of 617 named inputs (same maths: per-column Normalization then concatenate).

Variants (same split, same init per seed):
  verbatim : class-sorted rows, tf.data without shuffle, batch(32, drop_remainder=True)
  shuffled : same rows, model.fit(numpy, batch_size=32, shuffle=True) -> reshuffled each epoch, no tail drop

  verbatim_keras3map : verbatim + the column mapping the authors' 617-input model gets under Keras 3:
             dict flattened in sorted-key order (f1, f10, f100, ...) and matched to inputs f1, f2, f3, ...
             by position, so feature f10 is normalised with the statistics of f2, etc.
  shuffled_keras3map : shuffled + the same mapping
  shuffled_torchinit : shuffled, but PyTorch nn.Linear default init (U(+-1/sqrt(fan_in)) weights and biases)
  shuffled_strat70   : shuffled, but the group's split: stratified 70/20/10 (sklearn, seeded)
  fixedperm          : one seeded permutation reused every epoch (the group's NoCL order), tail kept
  shuffled_eps8      : shuffled, Adam epsilon 1e-8 (PyTorch default) instead of Keras' 1e-7

Usage (authors' env):
  ../.venv-author-tf/Scripts/python.exe tools/gap_analysis/isolet_keras_replica.py <csv> <out_dir> <variant> <seed> [epochs]
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers

csv_path, out_dir, variant, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 200
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

CLASS = "class"
raw = pd.read_csv(csv_path)
# dataset.py:37-40 -> groupby(class) then pd.concat(all_data): rows sorted by class, original order within class
data = pd.concat([g for _, g in raw.groupby(CLASS, as_index=False)])

if variant == "shuffled_strat70":
    from sklearn.model_selection import train_test_split
    train_df, rest = train_test_split(data, train_size=0.7, stratify=data[CLASS], random_state=seed)
    val_df, test_df = train_test_split(rest, train_size=2 / 3, stratify=rest[CLASS], random_state=seed)
    train_df = train_df.sort_index()  # keep class-sorted row order; fit() reshuffles anyway
else:
    # curriculum_lib.py:238-245, seeded here so all variants share the split
    val_df = data.sample(frac=0.2, random_state=seed)
    train_df = data.drop(val_df.index)
    test_df = train_df.sample(frac=0.1, random_state=seed + 10_000)
    train_df = train_df.drop(test_df.index)

feat = [c for c in data.columns if c != CLASS]
Xtr, ytr = train_df[feat].to_numpy("float32"), train_df[CLASS].to_numpy("int64")
Xva, yva = val_df[feat].to_numpy("float32"), val_df[CLASS].to_numpy("int64")
Xte, yte = test_df[feat].to_numpy("float32"), test_df[CLASS].to_numpy("int64")

keras.utils.set_random_seed(seed)
# Authors adapt each column's Normalization on the drop_remainder training dataset
n_keep = (len(Xtr) // 32) * 32
norm = layers.Normalization(axis=-1)
norm.adapt(Xtr[:n_keep])  # statistics stay attached to positions f1, f2, f3, ...
if variant.endswith("_keras3map"):
    # position i now receives feature sorted(feat)[i]; it is still normalised with the stats of feat[i]
    order = [feat.index(c) for c in sorted(feat)]
    Xtr, Xva, Xte = Xtr[:, order], Xva[:, order], Xte[:, order]
    variant_order = variant.replace("_keras3map", "")
else:
    variant_order = variant.replace("_torchinit", "").replace("_strat70", "").replace("_eps8", "")

if variant.endswith("_torchinit"):
    def torch_like(fan_in):
        b = 1.0 / np.sqrt(fan_in)
        return keras.initializers.RandomUniform(-b, b)
    k1, b1 = torch_like(len(feat)), torch_like(len(feat))
    k2, b2 = torch_like(512), torch_like(512)
else:
    k1, b1, k2, b2 = "glorot_uniform", "zeros", "glorot_uniform", "zeros"

inp = keras.Input(shape=(len(feat),))
h = norm(inp)
h = layers.Dense(512, activation="relu", name="Hidden_1", kernel_initializer=k1, bias_initializer=b1)(h)  # ISOLET: 1 layer, 512, relu
h = layers.Dropout(0.0, name="Dropout")(h)
out = layers.Dense(26, activation="softmax", name="Output", kernel_initializer=k2, bias_initializer=b2)(h)
model = keras.Model(inp, out)
opt = keras.optimizers.Adam(epsilon=1e-8) if variant.endswith("_eps8") else "adam"  # PyTorch default eps
model.compile(optimizer=opt,loss=keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])

val_ds = tf.data.Dataset.from_tensor_slices((Xva, yva)).batch(32, drop_remainder=True)
t0 = time.time()
if variant_order == "verbatim":
    tr_ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).batch(32, drop_remainder=True)
    hist = model.fit(tr_ds, epochs=epochs, validation_data=val_ds, verbose=0)
elif variant_order == "fixedperm":
    # the group's NoCL: one seeded permutation, same batches every epoch, tail kept
    p = np.random.RandomState(seed).permutation(len(Xtr))
    tr_ds = tf.data.Dataset.from_tensor_slices((Xtr[p], ytr[p])).batch(32)
    hist = model.fit(tr_ds, epochs=epochs, validation_data=val_ds, verbose=0)
elif variant_order == "shuffled":
    hist = model.fit(Xtr, ytr, batch_size=32, epochs=epochs, shuffle=True, validation_data=val_ds, verbose=0)
else:
    raise SystemExit(f"unknown variant {variant}")

pred = model.predict(Xte, verbose=0).argmax(1)
acc = float((pred == yte).mean() * 100)
res = {
    "variant": variant, "seed": seed, "epochs": epochs,
    "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
    "test_accuracy": acc,
    "final_train_loss": float(hist.history["loss"][-1]),
    "loss": [float(v) for v in hist.history["loss"]],
    "duration_seconds": time.time() - t0,
    "tf": tf.__version__, "keras": keras.__version__,
}
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, f"{variant}_s{seed:02d}.json"), "w") as f:
    json.dump(res, f)
print(variant, seed, f"acc={acc:.2f}", f"loss={res['final_train_loss']:.4f}", f"{res['duration_seconds']:.0f}s")
