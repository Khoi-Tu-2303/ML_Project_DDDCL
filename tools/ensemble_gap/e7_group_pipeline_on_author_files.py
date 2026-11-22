"""E7 - PIPELINE CỦA NHÓM đọc hai file ensemble của tác giả: accuracy đổi bao nhiêu?

Giữ nguyên pipeline nhóm: `execute_single_run` (6 chiến lược, MLP (64,32), Adam, 600 epoch, cấu hình
configs/ensemble.yaml), `evaluate_ddcl_6strategy_ensemble`, `evaluate_standard_paper_baseline` (hòa phiếu theo prior).
Chỉ thay NGUỒN DỮ LIỆU: `runner.get_dataset_bundle_smart` được vá để trả về bundle dựng từ file của tác giả, và các
split được ghi ra thư mục riêng. Mỗi hàng của train file và test file có một ID riêng (giá trị trùng giữa hai file
vẫn được giữ), nên pipeline thấy đúng những gì code tác giả thấy khi đọc hai file.

Hai điều kiện (cùng tập test cố định của tác giả, cùng quy mô val 20%):
  A  author     : train = ensemble/<tập>.csv ; test = ensemble/<tập>_test.csv
  B  complement : train = dữ liệu đầy đủ trừ đúng các hàng test (multiset) ; test như trên
Val = 20% hàng ngẫu nhiên của file train (như tác giả; theo seed). Điều kiện G (chia 70/20/10 phân tầng của nhóm)
đã có sẵn ở outputs/ensemble (30 seed) và được dùng để so sánh ở e7_summarize.py.

Chạy (môi trường nhóm), từ thư mục ML_Project_DDDCL:
  .venv/Scripts/python.exe tools/ensemble_gap/e7_group_pipeline_on_author_files.py --dataset haberman --condition A --seeds 0 1 2
Kết quả: outputs/ensemble_gap/e7_group_pipeline/<điều kiện>/<tập>_s<seed>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
torch.set_num_threads(1)

from dddcl import runner                                              # noqa: E402
from dddcl.data.hf import DatasetBundle                               # noqa: E402
from dddcl.data.preprocess import prepare_processed_split            # noqa: E402
from dddcl.data.splits import (SplitBundle, compute_dataset_fingerprint, load_split, save_split)  # noqa: E402
from dddcl.ensemble import evaluate_ddcl_6strategy_ensemble, evaluate_standard_paper_baseline  # noqa: E402

AUTHOR = ROOT.parent / "DDCL" / "RealData"
OUT = ROOT / "outputs" / "ensemble_gap" / "e7_group_pipeline"
DS = {"haberman": ("Haberman", "Haberman"), "liver": ("Liver_Disorder", "Liver Disorder"),
      "pima": ("Pima_Indians_Diabetes", "Pima Indians Diabetes"), "new_thyroid": ("New-Thyroid", "New-Thyroid")}
STRATS = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
ROUND = 6


def rows(df):
    return [tuple(r) for r in df.round(ROUND).values.tolist()]


def complement(full: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    need = Counter(rows(test))
    keep = []
    for i, r in enumerate(rows(full)):
        if need[r] > 0:
            need[r] -= 1
        else:
            keep.append(i)
    assert sum(need.values()) == 0
    return full.iloc[keep].reset_index(drop=True)


def build_bundle(ds: str, train_file: pd.DataFrame, test_file: pd.DataFrame) -> DatasetBundle:
    feats = [c for c in train_file.columns if c != "class"]
    tr = train_file.assign(row_id=[f"tr:{i:05d}" for i in range(len(train_file))])
    te = test_file[train_file.columns].assign(row_id=[f"te:{i:05d}" for i in range(len(test_file))])
    frame = pd.concat([tr, te], ignore_index=True).rename(columns={"class": "label"})
    frame = frame[["row_id", *feats, "label"]]
    frame["label"] = frame["label"].astype(int)
    return DatasetBundle(dataset_id=ds, frame=frame, feature_columns=feats, label_column="label",
                         row_id_column="row_id", metadata_columns=[], label_mapping={}, label_meanings={},
                         data_revision="author_ensemble_files", manifest_hash="author_ensemble_files",
                         n_classes=int(frame["label"].nunique()))


def make_split(bundle: DatasetBundle, n_train_file: int, seed: int, protocol_id: str) -> SplitBundle:
    ids = bundle.frame["row_id"].tolist()
    tr_ids, te_ids = ids[:n_train_file], ids[n_train_file:]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(tr_ids))
    n_val = int(round(0.2 * len(tr_ids)))                    # pandas sample(frac=0.2) của tác giả
    val_ids = [tr_ids[i] for i in perm[:n_val]]
    train_ids = [tr_ids[i] for i in sorted(perm[n_val:])]    # giữ thứ tự file như tác giả (drop theo chỉ số)
    lab = dict(zip(bundle.frame["row_id"], bundle.frame["label"]))
    cnt = lambda s: {str(k): int(v) for k, v in Counter(lab[i] for i in s).items()}  # noqa: E731
    return SplitBundle(protocol_id=protocol_id, dataset_id=bundle.dataset_id, split_seed=seed,
                       dataset_fingerprint=compute_dataset_fingerprint(bundle), train_ids=train_ids,
                       validation_ids=val_ids, test_ids=te_ids,
                       class_counts={"train": cnt(train_ids), "validation": cnt(val_ids), "test": cnt(te_ids),
                                     "total": cnt(ids)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DS))
    ap.add_argument("--condition", required=True, choices=["A", "B"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="mặc định: lấy từ configs/ensemble.yaml (600)")
    args = ap.parse_args()
    ds = args.dataset
    ens_name, ecols_name = DS[ds]

    cfg = runner.load_yaml_or_json_config(ROOT / "configs" / "ensemble.yaml")
    if args.epochs:
        cfg["epochs"] = args.epochs
    cfg["tracking"] = {**(cfg.get("tracking") or {}), "mode": "disabled"}
    protocol_id = str(cfg.get("protocol_id", "paper_interpretation_clean_v1"))

    test_file = pd.read_csv(AUTHOR / "ensemble" / f"{ens_name}_test.csv")
    if args.condition == "A":
        train_file = pd.read_csv(AUTHOR / "ensemble" / f"{ens_name}.csv")
    else:
        train_file = complement(pd.read_csv(AUTHOR / "ecols" / f"{ecols_name}.csv"), test_file)
    bundle = build_bundle(ds, train_file, test_file)
    runner.get_dataset_bundle_smart = lambda dataset_id, raw_config, release_dir="hf_release": bundle

    base = OUT / args.condition
    members_dir, splits_dir = base / "members", base / "splits"
    base.mkdir(parents=True, exist_ok=True)
    train_keys = None

    for seed in args.seeds:
        target = base / f"{ds}_s{seed}.json"
        if target.exists():
            continue
        t0 = time.time()
        split = make_split(bundle, len(train_file), seed, protocol_id)
        save_split(split, out_dir=splits_dir)
        member = {}
        for strat in STRATS:
            m = runner.execute_single_run(raw_config=cfg, dataset_id=ds, strategy=strat, seed=seed,
                                          runs_dir=members_dir, splits_dir=splits_dir, release_dir="unused")
            if m.get("status") == "skipped_already_completed":
                m = json.loads((members_dir / f"{ds}_{strat}_s{seed}" / "metrics.json").read_text(encoding="utf-8"))
            member[strat] = m["test_accuracy"]
        res = evaluate_ddcl_6strategy_ensemble(dataset_id=ds, seed=seed, runs_dir=members_dir,
                                               splits_dir=splits_dir, protocol_id=protocol_id)
        sb = load_split(splits_dir / protocol_id / ds / f"seed_{seed}.json", bundle=bundle)
        proc = prepare_processed_split(bundle, sb, train_order=str(cfg.get("train_order", "split")))
        std = evaluate_standard_paper_baseline(
            processed_X_train=proc.X_train_scaled, y_train=proc.y_train, processed_X_test=proc.X_test_scaled,
            y_test=proc.y_test, test_ids=proc.test_ids, dataset_id=ds, seed=seed,
            nn_prediction_file=members_dir / f"{ds}_no_curriculum_s{seed}" / "predictions.csv")
        # tỷ lệ hàng test có giá trị nằm trong phần train mà mạng thực sự nhận (train 80% của file)
        tk = {tuple(r) for r in np.round(proc.X_train_raw, 4).tolist()}
        seen = float(np.mean([tuple(r) in tk for r in np.round(proc.X_test_raw, 4).tolist()]))
        rec = {"dataset": ds, "condition": args.condition, "seed": seed, "n_train": len(sb.train_ids),
               "n_val": len(sb.validation_ids), "n_test": len(sb.test_ids), "frac_test_value_in_train": seen,
               "ddcl_ensemble_acc": res.metrics["accuracy"], "ddcl_ties": res.tie_count,
               "ddcl_disagreement": res.diversity_stats["pairwise_disagreement_rate"],
               "standard_ensemble_acc": std.metrics["accuracy"], "standard_ties": std.tie_count,
               "member_acc": member, "member_mean_acc": float(np.mean(list(member.values()))),
               "ddcl_balanced_acc": res.metrics.get("balanced_accuracy"), "duration_seconds": time.time() - t0}
        target.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[{ds}/{args.condition}] s{seed}: DDCL={rec['ddcl_ensemble_acc']:.3f} STD={rec['standard_ensemble_acc']:.3f} "
              f"members={rec['member_mean_acc']:.3f} seen={seen:.2f} {rec['duration_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
