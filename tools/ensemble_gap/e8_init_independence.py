"""E8 - Khởi tạo ngẫu nhiên độc lập giữa các thành viên có làm ensemble tốt hơn không?

Trong code tác giả không có seed nào (grep "seed" trong DDCL/*.py: 0 kết quả): 6 mạng của DDCL Ensemble khởi tạo độc lập
và mỗi mạng có validation split 20% ngẫu nhiên riêng. Pipeline nhóm cho cả 6 mạng cùng seed => cùng khởi tạo, cùng split.
Thí nghiệm này đổi TỪNG yếu tố một trong pipeline nhóm (giữ nguyên mọi thứ khác), trên file tác giả (A) và phần bù đúng (B):

  S   (cơ sở, = E7)  khởi tạo chung , split chung
  I   khởi tạo ĐỘC LẬP, split chung     -> chỉ đo tác động của khởi tạo
  V   khởi tạo chung , split ĐỘC LẬP   -> chỉ đo tác động của validation split riêng
  IV  khởi tạo ĐỘC LẬP, split ĐỘC LẬP  -> giống cách code tác giả

Khởi tạo độc lập được cô lập tuyệt đối: `runner.create_mlp_model` được vá để ép tham số `seed` (khởi tạo trọng số) thành
một giá trị riêng cho từng thành viên; seed dùng cho thứ tự curriculum/SMOTE vẫn là seed chung. Split độc lập: mỗi thành
viên đọc một split riêng (val 20% rút lại theo seed của thành viên) qua splits_dir riêng; tập test không đổi.
Bỏ phiếu và Standard Ensemble dùng đúng hàm của nhóm (`align_member_predictions`, `hard_voting_with_tie_break`,
`evaluate_standard_paper_baseline`).

Chạy (môi trường nhóm), từ ML_Project_DDDCL:
  .venv/Scripts/python.exe tools/ensemble_gap/e8_init_independence.py --dataset haberman --condition A --cell I --seeds 0 1 2
Kết quả: outputs/ensemble_gap/e8_init_independence/<điều kiện>_<ô>/<tập>_s<seed>.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_group_pipeline_on_author_files as e7   # noqa: E402  (dùng lại build_bundle, make_split, complement, ...)

from dddcl import runner                                              # noqa: E402
from dddcl.data.preprocess import prepare_processed_split            # noqa: E402
from dddcl.data.splits import load_split, save_split                 # noqa: E402
from dddcl.ensemble import (align_member_predictions, compute_pairwise_disagreement,  # noqa: E402
                            evaluate_standard_paper_baseline, hard_voting_with_tie_break, load_predictions_csv)
from dddcl.metrics import compute_classification_metrics             # noqa: E402

ROOT = e7.ROOT
OUT = ROOT / "outputs" / "ensemble_gap" / "e8_init_independence"
CELLS = {"I": (True, False), "V": (False, True), "IV": (True, True)}    # (khởi tạo độc lập, split độc lập)

_init_seed = {"value": None}
_orig_create = runner.create_mlp_model


def _patched_create(*args, **kwargs):
    if _init_seed["value"] is not None:
        kwargs["seed"] = _init_seed["value"]
    return _orig_create(*args, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(e7.DS))
    ap.add_argument("--condition", required=True, choices=["A", "B"])
    ap.add_argument("--cell", required=True, choices=list(CELLS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()
    ds = args.dataset
    ens_name, ecols_name = e7.DS[ds]
    indep_init, indep_split = CELLS[args.cell]

    cfg = runner.load_yaml_or_json_config(ROOT / "configs" / "ensemble.yaml")
    cfg["tracking"] = {**(cfg.get("tracking") or {}), "mode": "disabled"}
    protocol_id = str(cfg.get("protocol_id", "paper_interpretation_clean_v1"))

    test_file = pd.read_csv(e7.AUTHOR / "ensemble" / f"{ens_name}_test.csv")
    if args.condition == "A":
        train_file = pd.read_csv(e7.AUTHOR / "ensemble" / f"{ens_name}.csv")
    else:
        train_file = e7.complement(pd.read_csv(e7.AUTHOR / "ecols" / f"{ecols_name}.csv"), test_file)
    bundle = e7.build_bundle(ds, train_file, test_file)
    runner.get_dataset_bundle_smart = lambda dataset_id, raw_config, release_dir="hf_release": bundle
    runner.create_mlp_model = _patched_create

    base = OUT / f"{args.condition}_{args.cell}"
    base.mkdir(parents=True, exist_ok=True)
    members_dir = base / "members"

    for seed in args.seeds:
        target = base / f"{ds}_s{seed}.json"
        if target.exists():
            continue
        t0 = time.time()
        base_split = e7.make_split(bundle, len(train_file), seed, protocol_id)
        preds, member_acc, splits_k = [], {}, {}
        for k, strat in enumerate(e7.STRATS):
            # split của thành viên k: chung (base) hoặc rút lại val theo seed riêng
            sp = e7.make_split(bundle, len(train_file), 1000 * seed + k + 1, protocol_id) if indep_split else base_split
            sp = dataclasses.replace(sp, split_seed=seed)            # file đặt tên theo seed cơ sở để runner tìm thấy
            sdir = base / "splits" / f"{ds}_s{seed}_k{k}"
            save_split(sp, out_dir=sdir)
            splits_k[strat] = (sdir, sp)
            _init_seed["value"] = (5000 + 100 * seed + k) if indep_init else seed   # seed khởi tạo trọng số
            m = runner.execute_single_run(raw_config=cfg, dataset_id=ds, strategy=strat, seed=seed,
                                          runs_dir=members_dir, splits_dir=sdir, release_dir="unused")
            run_dir = members_dir / f"{ds}_{strat}_s{seed}"
            if m.get("status") == "skipped_already_completed":
                m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            member_acc[strat] = m["test_accuracy"]
            preds.append(load_predictions_csv(run_dir / "predictions.csv", member_id=strat))
        _init_seed["value"] = None

        test_ids = base_split.test_ids
        _, y_true, votes = align_member_predictions(preds, expected_ids=test_ids)
        prior = {int(k_): int(v) for k_, v in base_split.class_counts["train"].items()}
        ens_pred, ties = hard_voting_with_tie_break(votes_matrix=votes, train_class_prior=prior)
        ddcl = compute_classification_metrics(y_true, ens_pred)

        sdir0, sp0 = splits_k["no_curriculum"]
        sb = load_split(sdir0 / protocol_id / ds / f"seed_{seed}.json", bundle=bundle)
        proc = prepare_processed_split(bundle, sb, train_order=str(cfg.get("train_order", "split")))
        std = evaluate_standard_paper_baseline(
            processed_X_train=proc.X_train_scaled, y_train=proc.y_train, processed_X_test=proc.X_test_scaled,
            y_test=proc.y_test, test_ids=proc.test_ids, dataset_id=ds, seed=seed,
            nn_prediction_file=members_dir / f"{ds}_no_curriculum_s{seed}" / "predictions.csv")

        rec = {"dataset": ds, "condition": args.condition, "cell": args.cell, "seed": seed,
               "ddcl_ensemble_acc": ddcl["accuracy"], "ddcl_ties": ties,
               "ddcl_disagreement": compute_pairwise_disagreement(votes),
               "standard_ensemble_acc": std.metrics["accuracy"],
               "member_acc": member_acc, "member_mean_acc": float(np.mean(list(member_acc.values()))),
               "member_best_acc": float(np.max(list(member_acc.values()))), "duration_seconds": time.time() - t0}
        target.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[{ds}/{args.condition}/{args.cell}] s{seed}: DDCL={rec['ddcl_ensemble_acc']:.3f} "
              f"STD={rec['standard_ensemble_acc']:.3f} members={rec['member_mean_acc']:.3f} "
              f"dis={rec['ddcl_disagreement']:.3f} {rec['duration_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
