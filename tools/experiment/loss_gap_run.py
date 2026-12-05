"""Vì sao train loss của No Curriculum thấp hơn DDCL: thí nghiệm đổi từng yếu tố.

Biến thể (xem VARIANTS):
  control       no_curriculum, SMOTE tắt
  smote         ddcl_density + ddcl_point, SMOTE bật (thiết lập DDCL đang dùng)
  nosmote       như trên, SMOTE tắt (gốc để so hai biến thể dưới)
  strat         nosmote, giữ thứ tự dễ -> khó trong từng lớp nhưng trộn các lớp đúng tỉ lệ vào mọi batch
  batchshuffle  nosmote, giữ nguyên thành phần batch, xáo thứ tự batch mỗi epoch theo (seed, epoch)

Không sửa src/: các thay đổi được cắm bằng cách bọc hàm lúc chạy. Mỗi run ghi thêm train_eval.jsonl
(loss ở chế độ eval() trên train thật, sau mỗi epoch). W&B chạy offline.

Usage (chạy từ gốc repo):
  python tools/experiment/loss_gap_run.py                                   # mọi biến thể, 4 dataset, 30 seed
  python tools/experiment/loss_gap_run.py --variant strat --dataset haberman --seeds 0 1
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from dddcl import runner
from dddcl.training import loop

DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic"]
DDCL = ["ddcl_density", "ddcl_point"]
# tên biến thể -> (config gốc, danh sách strategy, SMOTE bật?)
VARIANTS = {
    "control": ("configs/empirical/single_model_empirical_base.yaml", ["no_curriculum"], False),
    "smote": ("configs/empirical/single_model_empirical_ddcl.yaml", DDCL, True),
    "nosmote": ("configs/empirical/single_model_empirical_ddcl.yaml", DDCL, False),
    "strat": ("configs/empirical/single_model_empirical_ddcl.yaml", DDCL, False),
    "batchshuffle": ("configs/empirical/single_model_empirical_ddcl.yaml", DDCL, False),
}
OUT_ROOT = Path("outputs/loss_gap")

_ORIG_PREPARE = runner.prepare_curriculum_for_run
_ORIG_EVALUATE = loop.evaluate_dataset
_ORIG_EPOCH = loop.train_single_epoch_standard


def variant_config(variant: str, epochs: int | None = None) -> dict:
    """Config trong bộ nhớ của một biến thể: đọc YAML gốc rồi ghi đè phần liên quan.

    Tham số:
        variant: khóa trong VARIANTS.
        epochs: ghi đè số epoch (chỉ dùng khi chạy thử).
    Trả về:
        dict config dùng cho runner.execute_single_run.
    """
    path, strategies, smote = VARIANTS[variant]
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["datasets"] = DATASETS
    config["strategies"] = strategies
    config["smote"] = {**config["smote"], "enabled": smote}
    config["tracking"] = {**config["tracking"], "mode": "offline", "tags": ["empirical", "loss_gap"],
                          "run_suffix": f"gap_{variant}"}
    if epochs is not None:
        config["epochs"] = epochs
    return config


def stratified_order(ordered_ids: list, label_of: dict) -> list:
    """Trộn các lớp theo tỉ lệ, giữ nguyên thứ tự dễ -> khó bên trong mỗi lớp.

    Mẫu thứ k (đếm từ 0) của lớp có n mẫu nhận khóa (k + 0.5) / n; sắp theo (khóa, lớp).

    Tham số:
        ordered_ids: thứ tự học của chiến lược DDCL.
        label_of: id -> nhãn lớp.
    Trả về:
        Danh sách id theo thứ tự mới (cùng tập phần tử).
    """
    sizes = Counter(label_of[i] for i in ordered_ids)
    seen: Counter = Counter()
    keys = {}
    for sid in ordered_ids:
        c = label_of[sid]
        keys[sid] = ((seen[c] + 0.5) / sizes[c], c)
        seen[c] += 1
    new_order = sorted(ordered_ids, key=keys.__getitem__)
    assert sorted(map(str, new_order)) == sorted(map(str, ordered_ids))
    for c in sizes:
        assert [i for i in new_order if label_of[i] == c] == [i for i in ordered_ids if label_of[i] == c]
    return new_order


def install_hooks(variant: str, seed: int) -> list:
    """Bọc các hàm của pipeline cho một run.

    Tham số:
        variant: khóa trong VARIANTS.
        seed: seed của run (dùng cho việc xáo thứ tự batch).
    Trả về:
        Danh sách sẽ được điền train loss eval() sau mỗi epoch.
    """
    state: dict = {}
    train_losses: list = []
    epoch_counter = [0]

    def prepare(**kwargs):
        result, train_X, y, ids = _ORIG_PREPARE(**kwargs)
        # Loss eval() đo trên mẫu train thật, không tính mẫu SMOTE
        state["X"], state["y"] = kwargs["processed_train_X"], kwargs["train_y"]
        if variant == "strat":
            label_of = {sid: int(label) for sid, label in zip(ids, y)}
            result = dataclasses.replace(result, ordered_train_ids=stratified_order(result.ordered_train_ids, label_of))
        return result, train_X, y, ids

    def evaluate(model, X, y, num_classes=None):
        # train_dddcl_model gọi hàm này đúng một lần mỗi epoch (cho validation)
        output = _ORIG_EVALUATE(model=model, X=X, y=y, num_classes=num_classes)
        loss, metrics = _ORIG_EVALUATE(model=model, X=state["X"], y=state["y"], num_classes=num_classes)
        train_losses.append({"epoch": len(train_losses) + 1, "train_eval_loss": loss,
                             "train_eval_accuracy": float(metrics["accuracy"])})
        return output

    def epoch_fn(model, optimizer, batches):
        epoch_counter[0] += 1
        if variant == "batchshuffle":
            order = np.random.RandomState([seed, epoch_counter[0]]).permutation(len(batches))
            batches = [batches[i] for i in order]
        return _ORIG_EPOCH(model=model, optimizer=optimizer, batches=batches)

    runner.prepare_curriculum_for_run = prepare
    loop.evaluate_dataset = evaluate
    loop.train_single_epoch_standard = epoch_fn
    return train_losses


def run_one(variant: str, config: dict, dataset: str, strategy: str, seed: int, root: Path) -> bool:
    """Chạy một run nếu chưa xong.

    Trả về:
        True nếu vừa huấn luyện, False nếu run đã xong từ trước.
    """
    runs_dir = root / variant
    run_path = runs_dir / runner.full_run_id(config, dataset, strategy, seed)
    train_file = run_path / "train_eval.jsonl"
    if (run_path / "status.json").is_file() and train_file.is_file():
        return False
    if run_path.exists():
        shutil.rmtree(run_path)  # run dở dang của chính thí nghiệm này: chạy lại từ đầu, tránh trace bị nối tiếp
    train_losses = install_hooks(variant, seed)
    runner.execute_single_run(config, dataset, strategy, seed, runs_dir=runs_dir,
                              extra_fields={"variant": variant}, resume=False)
    assert len(train_losses) == config["epochs"], f"{run_path.name}: {len(train_losses)} epoch được đo"
    train_file.write_text("".join(json.dumps(r) + "\n" for r in train_losses), encoding="utf-8")
    return True


def main() -> None:
    """Chạy ma trận biến thể x dataset x strategy x seed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
    parser.add_argument("--epochs", type=int, help="ghi đè số epoch (chạy thử)")
    parser.add_argument("--out", type=Path, default=OUT_ROOT, help="thư mục gốc cho kết quả")
    args = parser.parse_args()

    for variant in args.variant:
        config = variant_config(variant, args.epochs)
        for dataset in args.dataset:
            for strategy in config["strategies"]:
                done = sum(run_one(variant, config, dataset, strategy, seed, args.out) for seed in args.seeds)
                print(f"[{variant}] {dataset} {strategy}: chạy mới {done}/{len(args.seeds)}", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
