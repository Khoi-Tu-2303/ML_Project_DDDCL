"""E2 - Chạy lại Table 3 bằng NGUYÊN VĂN code tác giả, có đối chứng nhân quả.

Không sửa file nào trong ML/DDCL. Script này thay `distribution.py` (cần hộp thoại tkinter) bằng vòng lặp tương
đương cho chế độ ensemble: mỗi chiến lược 0..5 gọi `curriculum_lib.experiments_neural_network(..., 'train_and_save',
ensemble_mode=True)` (600 epoch, đúng nhánh mà Table 3 phải dùng), SVM gọi `experiments_svm(use_ensemble=True)`.
Hai đường đo được gắn thêm (không đổi thuật toán):
  * callback dự đoán tập test ở các epoch kiểm tra (25..600). Dự đoán ở epoch 600 chính là thứ `load_and_predict`
    sẽ cho, vì nó nạp đúng trọng số này;
  * bắt `training_df` thực sự (80% file train sau khi tách validation ngẫu nhiên) để biết mỗi hàng test có được
    mạng nhìn thấy khi huấn luyện hay không.

Hai điều kiện, CÙNG tập test cố định của tác giả và CÙNG kích thước train:
  A  author     : train = RealData/ensemble/<tập>.csv như tác giả phát hành.
  B  complement : train = RealData/ecols/<tập đầy đủ> trừ đúng các hàng test (multiset). Bản sao tự nhiên của
                  benchmark được giữ nguyên; chỉ bỏ phần chồng lấn do cách tạo file.

Chạy (môi trường TF của tác giả), từ ML_Project_DDDCL:
  .venv-author-tf/Scripts/python.exe tools/experiment/author_code_ensemble.py \
      --dataset Haberman --condition author --seeds 0 1 2
Kết quả: ML_Project_DDDCL/outputs/ensemble_gap/e2_author_runs/<tập>/<điều kiện>/seed_<s>.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]          # ML_Project_DDDCL
AUTHOR_DIR = ROOT.parent / "DDCL"
OUT_ROOT = ROOT / "outputs" / "ensemble_gap" / "e2_author_runs"
sys.path.insert(0, str(AUTHOR_DIR))

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import tensorflow as tf                 # noqa: E402
from tensorflow import keras            # noqa: E402

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

import curriculum_lib as cl             # noqa: E402  (code tác giả)
from constants import CLASS_COL, CLS_BIN, CLS_MULTI, TrainingStrategies as TS  # noqa: E402
from dataset import Dataset             # noqa: E402  (code tác giả)

ECOLS_NAME = {"Haberman": "Haberman", "Liver_Disorder": "Liver Disorder",
              "Pima_Indians_Diabetes": "Pima Indians Diabetes", "New-Thyroid": "New-Thyroid"}
CHECKPOINTS = [25, 50, 100, 200, 300, 400, 500, 600]
BATCH_SIZE = 32
ROUND = 6


def key_rows(df: pd.DataFrame) -> list[tuple]:
    return [tuple(r) for r in df.drop(columns=CLASS_COL).astype(float).round(ROUND).values.tolist()]


def make_complement(full: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = lambda d: [tuple(r) for r in d.round(ROUND).values.tolist()]  # noqa: E731
    need = Counter(rows(test))
    keep = []
    for i, r in enumerate(rows(full)):
        if need[r] > 0:
            need[r] -= 1
        else:
            keep.append(i)
    assert sum(need.values()) == 0
    return full.iloc[keep].reset_index(drop=True)


def build_train_dataset(experiment_dataset: Dataset, strategy: int):
    """Sao y các nhánh của distribution.py."""
    oversample = strategy in (TS.CL_DENSITY, TS.CL_POINT, TS.SP_DENSITY, TS.SP_POINT)
    spl = strategy in (TS.SELF_PACED, TS.SP_DENSITY, TS.SP_POINT)
    if strategy in (TS.NO_CL, TS.SELF_PACED):
        train = pd.concat(experiment_dataset.all_data, ignore_index=True)
    elif strategy in (TS.CL_DENSITY, TS.SP_DENSITY):
        train = experiment_dataset.prepare_curriculum(oversample, False)
    else:
        train = experiment_dataset.prepare_curriculum(oversample, True)
    return train, spl


class CheckpointPredict(keras.callbacks.Callback):
    """Dự đoán tập test ở các epoch kiểm tra, cùng quy tắc làm tròn/argmax với dataset_nn_predict."""

    def __init__(self, test_df: pd.DataFrame, class_labels: list, store: dict):
        super().__init__()
        feats = test_df.drop(columns=CLASS_COL)
        self.inputs = {c: tf.convert_to_tensor(feats[c]) for c in feats.columns}
        self.class_labels = class_labels
        self.store = store

    def on_epoch_end(self, epoch, logs=None):
        ep = epoch + 1
        if ep not in CHECKPOINTS:
            return
        p = self.model.predict(self.inputs, verbose=0)
        if len(self.class_labels) > 2:
            pred = [self.class_labels[i] for i in np.argmax(p, axis=1)]
        else:
            pred = np.round(p[:, 0]).astype(int).tolist()
        self.store[str(ep)] = [int(v) for v in pred]


def install_hooks(state: dict) -> None:
    """Bọc hàm của tác giả để (1) bắt training_df thực sự, (2) gắn callback dự đoán. Không đổi hành vi."""
    orig_to_ds = cl.dataframe_to_tf_dataset
    orig_create = cl.dataset_create_model

    def to_ds(df, col):
        state.setdefault("frames", []).append(df.copy())   # lần 1: training_df, lần 2: validation_df
        return orig_to_ds(df, col)

    def create(*a, **k):
        model = orig_create(*a, **k)
        orig_fit = model.fit

        def fit(*fa, **fk):
            fk["callbacks"] = list(fk.get("callbacks", [])) + [state["callback"]]
            fk["verbose"] = 0
            hist = orig_fit(*fa, **fk)
            state["history"] = {kk: [float(v) for v in vv] for kk, vv in hist.history.items()}
            return hist

        model.fit = fit
        return model

    cl.dataframe_to_tf_dataset = to_ds
    cl.dataset_create_model = create


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(ECOLS_NAME))
    ap.add_argument("--condition", required=True, choices=["author", "complement"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()

    ds = args.dataset
    out_dir = OUT_ROOT / ds / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    # Thư mục làm việc riêng cho mỗi tiến trình (tránh tranh chấp SavedModel khi chạy song song).
    work = OUT_ROOT / "_work" / f"{ds}_{args.condition}_s{args.seeds[0]}"
    (work / "RealData" / "ensemble").mkdir(parents=True, exist_ok=True)
    (work / "SavedModel").mkdir(parents=True, exist_ok=True)

    src_test = AUTHOR_DIR / "RealData" / "ensemble" / f"{ds}_test.csv"
    shutil.copy(src_test, work / "RealData" / "ensemble" / f"{ds}_test.csv")   # code tác giả đọc ./RealData/...
    test_df = pd.read_csv(src_test)
    if args.condition == "author":
        train_path = AUTHOR_DIR / "RealData" / "ensemble" / f"{ds}.csv"
    else:
        full = pd.read_csv(AUTHOR_DIR / "RealData" / "ecols" / f"{ECOLS_NAME[ds]}.csv")
        comp = make_complement(full, test_df)
        train_path = work / f"{ds}_complement.csv"
        comp.to_csv(train_path, index=False)
    train_file_df = pd.read_csv(train_path)
    train_file_keys = set(key_rows(train_file_df))
    test_keys = key_rows(test_df)
    os.chdir(work)

    state: dict = {}
    install_hooks(state)

    for seed in args.seeds:
        target = out_dir / f"seed_{seed:02d}.json"
        if target.exists():
            continue
        t0 = time.time()
        record = {"dataset": ds, "condition": args.condition, "seed": seed,
                  "train_file": str(train_path.name), "n_train_file": len(train_file_df),
                  "y_test": test_df[CLASS_COL].astype(int).tolist(),
                  "test_in_train_file": [k in train_file_keys for k in test_keys],
                  "members": {}}
        log = io.StringIO()
        nocl_train = None
        for strategy in range(6):
            name = TS.get_name(strategy)
            s = seed * 100 + strategy
            random.seed(s); np.random.seed(s); tf.keras.utils.set_random_seed(s)
            state.clear()
            preds: dict = {}
            with contextlib.redirect_stdout(log):
                exp_ds = Dataset(str(train_path), CLASS_COL)
                train_dataset, spl = build_train_dataset(exp_ds, strategy)
                if strategy == TS.NO_CL:
                    nocl_train = train_dataset.copy()
                class_labels = sorted(train_dataset[CLASS_COL].unique())
                state["callback"] = CheckpointPredict(test_df, [int(c) for c in class_labels], preds)
                cl.experiments_neural_network(train_dataset, CLASS_COL, BATCH_SIZE, ds, "train_and_save",
                                              f"ENSEMBLE-{ds}-{name}", 1, spl, True, [])
            trained_keys = set(key_rows(state["frames"][0]))
            val_keys = set(key_rows(state["frames"][1]))
            record["members"][name] = {
                "pred": preds,
                "test_in_training_df": [k in trained_keys for k in test_keys],
                "test_in_validation_df": [k in val_keys for k in test_keys],
                "n_training_df": len(state["frames"][0]),
                "final_train_acc": state["history"]["accuracy"][-1],
                "final_val_acc": state["history"].get("val_accuracy", [None])[-1],
            }
        # Standard Ensemble: NN + SVM. Thành viên NN dùng chính mạng NO_CL ở trên (cùng quy trình huấn luyện
        # train_and_save 600 epoch trên cùng file); SVM gọi hàm của tác giả.
        svm_out: list = []
        with contextlib.redirect_stdout(log):
            ctype = CLS_MULTI if len(sorted(nocl_train[CLASS_COL].unique())) > 2 else CLS_BIN
            cl.experiments_svm(nocl_train, CLASS_COL, ctype, True, ds, svm_out)
        record["svm_pred"] = svm_out[0]["prediction"].astype(int).tolist()
        record["duration_seconds"] = time.time() - t0
        for f in (work / "SavedModel").glob("*.keras"):
            f.unlink()
        target.write_text(json.dumps(record), encoding="utf-8")
        y = np.array(record["y_test"])
        accs = {k: float((np.array(v["pred"]["600"]) == y).mean()) for k, v in record["members"].items()}
        print(f"[{ds}/{args.condition}] seed {seed:02d} done in {record['duration_seconds']:.0f}s  "
              f"member acc@600={ {k: round(a, 3) for k, a in accs.items()} }  "
              f"svm={float((np.array(record['svm_pred']) == y).mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
