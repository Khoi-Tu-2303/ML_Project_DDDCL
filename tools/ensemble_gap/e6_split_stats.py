"""E6 - Thống kê train / val / test của code tác giả và số hàng chồng lấn, có loại trừ bản sao vốn có.

Chạy NGUYÊN VĂN phần chuẩn bị dữ liệu của `curriculum_lib.experiments_neural_network` (dòng 230-281: chia val 20%
ngẫu nhiên, dựng training_df, đọc/ chia test, dựng tf.data, Normalization.adapt) rồi DỪNG trước khi huấn luyện
(hook ném ngoại lệ ở `dataset_create_model`). Không sửa file nào trong ML/DDCL.

Hai chế độ:
  ensemble : test = RealData/ensemble/<tập>_test.csv (cố định), train = RealData/ensemble/<tập>.csv  (Table 3)
  single   : train_and_predict, test = training_df.sample(frac=0.1) trên file ecols. Chia theo CHỈ SỐ hàng nên các
             tập rời nhau về mặt vật lý => mọi trùng giá trị ở đây chỉ có thể là bản sao vốn có. Dùng làm ĐỐI CHỨNG.

Cách loại trừ bản sao vốn có (c_full(r) = số bản của giá trị hàng r trong dữ liệu đầy đủ):
  naive      : hàng test có giá trị xuất hiện ở tập kia (so khớp theo giá trị, gồm cả nhãn, làm tròn 6 chữ số)
  definite   : chỉ tính hàng test có c_full(r) = 1. Giá trị đó chỉ tồn tại ở MỘT hàng vật lý, nên nếu nó nằm trong
               train thì chắc chắn là cùng một hàng (không thể là bản sao vốn có)
  pigeonhole : (chỉ mức file) sum_r max(0, c_train(r) + c_test(r) - c_full(r)) = chặn dưới số hàng vật lý dùng chung
Ngoài ra: drop_remainder=True làm rơi (n mod 32) hàng CUỐI của training_df ở các chiến lược không SPL (tf.data không
xáo), nên có hàng nằm trong training_df nhưng không bao giờ được học. Script đếm riêng phần này.

Chạy (môi trường TF của tác giả), từ thư mục ML/:
  .venv-author-tf/Scripts/python.exe ML_Project_DDDCL/tools/ensemble_gap/e6_split_stats.py --dataset Haberman --seeds 20
Kết quả: outputs/ensemble_gap/e6_split_stats/<tập>.csv (mỗi dòng một chế độ x chiến lược x seed) và e6_static_<tập>.json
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
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
AUTHOR_DIR = ROOT.parent / "DDCL"
OUT = ROOT / "outputs" / "ensemble_gap" / "e6_split_stats"
sys.path.insert(0, str(AUTHOR_DIR))

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import tensorflow as tf                 # noqa: E402

import curriculum_lib as cl             # noqa: E402  (code tác giả)
from constants import CLASS_COL, TrainingStrategies as TS  # noqa: E402
from dataset import Dataset             # noqa: E402  (code tác giả)

ECOLS = {"Haberman": "Haberman", "Liver_Disorder": "Liver Disorder",
         "Pima_Indians_Diabetes": "Pima Indians Diabetes", "New-Thyroid": "New-Thyroid"}
BATCH = 32


class Stop(Exception):
    pass


def keys(df: pd.DataFrame) -> list[tuple]:
    d = df[sorted(df.columns)]
    return [tuple(r) for r in d.astype(float).round(6).values.tolist()]


def build_train_dataset(exp: Dataset, strategy: int):
    oversample = strategy in (TS.CL_DENSITY, TS.CL_POINT, TS.SP_DENSITY, TS.SP_POINT)
    spl = strategy in (TS.SELF_PACED, TS.SP_DENSITY, TS.SP_POINT)
    if strategy in (TS.NO_CL, TS.SELF_PACED):
        train = pd.concat(exp.all_data, ignore_index=True)
    elif strategy in (TS.CL_DENSITY, TS.SP_DENSITY):
        train = exp.prepare_curriculum(oversample, False)
    else:
        train = exp.prepare_curriculum(oversample, True)
    return train, spl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(ECOLS))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    ds = args.dataset
    OUT.mkdir(parents=True, exist_ok=True)

    ens_train = AUTHOR_DIR / "RealData" / "ensemble" / f"{ds}.csv"
    ens_test = AUTHOR_DIR / "RealData" / "ensemble" / f"{ds}_test.csv"
    full_path = AUTHOR_DIR / "RealData" / "ecols" / f"{ECOLS[ds]}.csv"
    full = pd.read_csv(full_path)
    test_df = pd.read_csv(ens_test)
    c_full = Counter(keys(full))

    # ---- mức file (tĩnh): so file train ensemble với file test ----
    c_tr, c_te = Counter(keys(pd.read_csv(ens_train))), Counter(keys(test_df))
    te_keys = keys(test_df)
    static = {
        "dataset": ds, "N_full": len(full), "n_train_file": int(sum(c_tr.values())), "n_test": len(test_df),
        "n_unique_values_full": len(c_full), "n_extra_copies_in_full": int(sum(v - 1 for v in c_full.values())),
        "test_rows_value_in_train_file_naive": sum(k in c_tr for k in te_keys),
        "test_rows_unique_in_full": sum(c_full[k] == 1 for k in te_keys),
        "test_rows_unique_in_full_and_in_train_file_definite": sum(c_full[k] == 1 and k in c_tr for k in te_keys),
        "pigeonhole_min_shared_physical_rows": int(sum(max(0, c_tr[k] + c_te[k] - c_full[k]) for k in c_te)),
    }
    (OUT / f"e6_static_{ds}.json").write_text(json.dumps(static, indent=1), encoding="utf-8")
    print(static, flush=True)

    work = OUT / "_work" / ds
    (work / "RealData" / "ensemble").mkdir(parents=True, exist_ok=True)
    shutil.copy(ens_test, work / "RealData" / "ensemble" / f"{ds}_test.csv")
    os.chdir(work)

    state: dict = {}
    orig_to_ds, orig_create = cl.dataframe_to_tf_dataset, cl.dataset_create_model

    def to_ds(df, col):
        state.setdefault("frames", []).append(df.copy())     # [0] training_df, [1] validation_df
        return orig_to_ds(df, col)

    def create(*a, **k):
        raise Stop

    cl.dataframe_to_tf_dataset, cl.dataset_create_model = to_ds, create

    rows = []
    for mode in ("ensemble", "single"):
        src = ens_train if mode == "ensemble" else full_path
        for strategy in range(6):
            for seed in range(args.seeds):
                np.random.seed(seed * 7 + strategy); random.seed(seed); tf.keras.utils.set_random_seed(seed)
                state.clear()
                with contextlib.redirect_stdout(io.StringIO()):
                    exp = Dataset(str(src), CLASS_COL)
                    train_dataset, spl = build_train_dataset(exp, strategy)
                    try:
                        cl.experiments_neural_network(
                            train_dataset, CLASS_COL, BATCH, ds,
                            "train_and_save" if mode == "ensemble" else "train_and_predict",
                            "stats", 1, spl, mode == "ensemble", [])
                    except Stop:
                        pass
                tr, val = state["frames"][0], state["frames"][1]
                if mode == "ensemble":
                    test = test_df
                else:   # chia theo chỉ số: test = phần còn lại của train_dataset sau khi bỏ val và training_df
                    test = train_dataset.drop(val.index).drop(tr.index)
                k_file, k_tr, k_val, k_te = keys(train_dataset), keys(tr), keys(val), keys(test)
                n_eff = len(tr) if spl else (len(tr) // BATCH) * BATCH
                s_file, s_tr, s_val, s_eff = set(k_file), set(k_tr), set(k_val), set(keys(tr.iloc[:n_eff]))
                uniq = [c_full[k] == 1 for k in k_te]
                f = lambda pred, only_unique=False: int(sum(  # noqa: E731
                    pred(k) and (u or not only_unique) for k, u in zip(k_te, uniq)))
                rec = {
                    "dataset": ds, "mode": mode, "strategy": TS.get_name(strategy), "seed": seed,
                    "n_train_file": len(train_dataset), "n_val": len(val), "n_training_df": len(tr),
                    "n_test": len(test), "n_effective_train_rows": n_eff, "n_dropped_tail": len(tr) - n_eff,
                    "test_unique_in_full": int(sum(uniq)),
                    "test_in_trainfile": f(lambda k: k in s_file), "test_in_trainfile_def": f(lambda k: k in s_file, True),
                    "test_in_training_df": f(lambda k: k in s_tr), "test_in_training_df_def": f(lambda k: k in s_tr, True),
                    "test_in_val_only": f(lambda k: k in s_val and k not in s_tr),
                    "test_in_val_only_def": f(lambda k: k in s_val and k not in s_tr, True),
                    "test_in_effective_train": f(lambda k: k in s_eff), "test_in_effective_train_def": f(lambda k: k in s_eff, True),
                    "test_in_dropped_tail_only": f(lambda k: k in s_tr and k not in s_eff),
                    "test_in_neither_train_nor_val": f(lambda k: k not in s_tr and k not in s_val),
                    "val_value_in_training_df": int(sum(k in s_tr for k in k_val)),   # val và training_df rời nhau theo chỉ số
                    "val_unique_in_full_and_in_training_df": int(sum(c_full[k] == 1 and k in s_tr for k in k_val)),
                }
                rows.append(rec)
        print(f"{ds} {mode} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{ds}.csv", index=False)


if __name__ == "__main__":
    main()
