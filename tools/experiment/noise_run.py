"""
Huấn luyện các chiến lược trên nhãn train bị bơm nhiễu. Validation và test giữ nhãn sạch.

Nhãn nhiễu được sinh bằng đúng các hàm và tham số của `noise_generate.py`, với seed nhiễu bằng
seed của run, nên mọi chiến lược nhận cùng một bộ nhãn. Nhiễu được bơm trước bước dựng curriculum.

Chạy từ thư mục gốc của repo (chạy lại cùng lệnh sẽ bỏ qua run đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/noise_run.py
    .\\.venv\\Scripts\\python.exe tools/experiment/noise_run.py --report-only

Kết quả: `outputs/label_noise/<loại>_<mức>/<run_id>/`, và `outputs/label_noise/results.csv`.
"""

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import dddcl.runner as runner

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_generate import NOISE_FUNCTIONS, SHARPNESS, TAIL_FRACTION  # noqa: E402

CONFIG_PATH = Path("configs/empirical/empirical_label_noise.yaml")
NOISE_RATES = [0.05, 0.10, 0.20, 0.30]
CLEAN_DIR, CLEAN_SUFFIX = Path("outputs/geometry_score"), "geometry_score"
METRICS = ["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]

_original_prepare = runner.prepare_processed_split


def variant_config(base, noise_type, rate):
    """
    Tạo config riêng cho một biến thể nhiễu.

    Tham số:
        base: config gốc đọc từ YAML.
        noise_type: tên loại nhiễu trong `NOISE_FUNCTIONS`.
        rate: mức nhiễu.

    Trả về:
        Bản sao của `base` với `runs_dir`, `run_suffix` và tag riêng cho biến thể.
    """
    cfg = copy.deepcopy(base)
    name = f"{noise_type}_{round(rate * 100):02d}"
    cfg["runs_dir"] = f"{base['runs_dir']}/{name}"
    cfg["tracking"]["run_suffix"] = f"noise_{name}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], noise_type, f"noise{round(rate * 100):02d}"]
    return cfg


def run_noisy(cfg, dataset, strategy, seed, noise_type, rate):
    """
    Chạy một run với nhãn train bị bơm nhiễu.

    Hàm tạm thay `runner.prepare_processed_split` để đổi `y_train` ngay sau bước tiền xử lý,
    và ghi thiết lập nhiễu vào `resolved_config.json`.

    Tham số:
        cfg: config của biến thể.
        dataset, strategy, seed: định danh run.
        noise_type, rate: loại và mức nhiễu.

    Trả về:
        dict metrics của run.
    """
    noise_fields = {"type": noise_type, "rate": rate, "seed": seed}
    if noise_type == "truncated":
        noise_fields["tail_fraction"] = TAIL_FRACTION
    if noise_type == "boundary":
        noise_fields["sharpness"] = SHARPNESS

    def prepare_with_noise(bundle, split):
        data = _original_prepare(bundle, split)
        y_noisy, _ = NOISE_FUNCTIONS[noise_type](np.asarray(data.X_train_raw), np.asarray(data.y_train), rate, seed)
        return dataclasses.replace(data, y_train=y_noisy)

    runner.prepare_processed_split = prepare_with_noise
    try:
        return runner.execute_single_run(
            raw_config=cfg, dataset_id=dataset, strategy=strategy, seed=seed,
            runs_dir=cfg["runs_dir"], resume=True, extra_fields={"label_noise": noise_fields},
        )
    finally:
        runner.prepare_processed_split = _original_prepare


def run_all(base):
    """Chạy mọi tổ hợp (loại, mức, dataset, chiến lược, seed) chưa hoàn thành."""
    jobs = [(n, r, d, s, k)
            for n in NOISE_FUNCTIONS for r in NOISE_RATES
            for d in base["datasets"] for s in base["strategies"] for k in base["seeds"]]
    configs = {(n, r): variant_config(base, n, r) for n in NOISE_FUNCTIONS for r in NOISE_RATES}
    for cfg in configs.values():
        runner.validate_matrix_config(cfg)

    failed, start = [], time.time()
    for i, (noise_type, rate, dataset, strategy, seed) in enumerate(jobs, 1):
        cfg = configs[(noise_type, rate)]
        run_id = runner.full_run_id(cfg, dataset, strategy, seed)
        if (Path(cfg["runs_dir"]) / run_id / "status.json").is_file():
            continue
        try:
            result = run_noisy(cfg, dataset, strategy, seed, noise_type, rate)
        except Exception as exc:  # chạy tiếp các run còn lại; chạy lại script để thử lại
            failed.append(run_id)
            print(f"[{i}/{len(jobs)}] {run_id} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] {run_id} acc={result['test_accuracy']:.4f} "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
    print(f"Xong. Số run lỗi: {len(failed)}")
    for run_id in failed:
        print("  ", run_id)


def report(base):
    """Gom metrics của mốc sạch và các run nhiễu vào `results.csv`, in bảng trung bình theo mức nhiễu."""
    variants = [("clean", 0.0, CLEAN_DIR, CLEAN_SUFFIX)]
    for noise_type in NOISE_FUNCTIONS:
        for rate in NOISE_RATES:
            cfg = variant_config(base, noise_type, rate)
            variants.append((noise_type, rate, Path(cfg["runs_dir"]), cfg["tracking"]["run_suffix"]))

    rows = []
    for noise_type, rate, directory, suffix in variants:
        for dataset in base["datasets"]:
            for strategy in base["strategies"]:
                for seed in base["seeds"]:
                    path = directory / f"{dataset}_{strategy}_s{seed}_{suffix}"
                    if not (path / "status.json").is_file():
                        continue
                    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                    rows.append({"noise_type": noise_type, "noise_rate": rate, "dataset": dataset,
                                 "strategy": strategy, "seed": seed, **{m: metrics[m] for m in METRICS}})
    results = pd.DataFrame(rows)
    Path(base["runs_dir"]).mkdir(parents=True, exist_ok=True)
    results.to_csv(Path(base["runs_dir"]) / "results.csv", index=False)
    print(f"Số run đọc được: {len(results)}")

    # Mốc sạch dùng chung cho cả ba loại nhiễu
    clean = results[results.noise_type == "clean"]
    results = pd.concat([results[results.noise_type != "clean"],
                         *[clean.assign(noise_type=n) for n in NOISE_FUNCTIONS]])
    for metric in METRICS[:2]:
        print(f"\n{metric} (%), trung bình trên các dataset và seed")
        table = results.pivot_table(index=["noise_type", "strategy"], columns="noise_rate", values=metric)
        print((100 * table).round(2).to_string())
    print("\ntest_balanced_accuracy (%) theo dataset, trung bình trên loại nhiễu và seed")
    table = results.pivot_table(index=["dataset", "strategy"], columns="noise_rate", values="test_balanced_accuracy")
    print((100 * table).round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện trên nhãn nhiễu")
    parser.add_argument("--report-only", action="store_true", help="Chỉ tổng hợp kết quả đã có")
    args = parser.parse_args()
    base = runner.load_yaml_or_json_config(CONFIG_PATH)
    if not args.report_only:
        run_all(base)
    report(base)


if __name__ == "__main__":
    main()
