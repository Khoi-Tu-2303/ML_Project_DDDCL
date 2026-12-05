"""
Khảo sát 30 seed trên liver: DDCL dồn mẫu nhiễu về cuối epoch có làm kết quả kém đi không.

Hai phần, cùng thiết lập huấn luyện `configs/empirical/empirical_label_noise.yaml`:
  A. Ma trận nhiễu: nhãn sạch và 3 loại x 4 mức, x (no_curriculum, ddcl_density, ddcl_point).
  B. Thứ tự batch: giữ nguyên thành phần batch của DDCL, đổi thứ tự học thành đảo ngược (khó -> dễ)
     hoặc hoán vị ngẫu nhiên cố định theo seed; thứ tự gốc (dễ -> khó) lấy từ phần A.
     Chạy ở nhãn sạch và nhiễu 20%, 30%.

Mọi run (kể cả mốc sạch) chạy với torch 1 luồng trong `outputs/label_noise_liver30/`. Số luồng làm
kết quả lệch ở mức dấu phẩy động tích lũy qua 200 epoch, nên không trộn với run trong
`outputs/label_noise/` và `outputs/geometry_score/` (chạy với số luồng mặc định).

Chạy từ thư mục gốc của repo (chạy lại cùng lệnh sẽ bỏ qua run đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/noise_liver30.py --workers 8
    .\\.venv\\Scripts\\python.exe tools/experiment/noise_liver30.py --report-only

Bảng tổng hợp: `outputs/label_noise_liver30/liver30_*.csv`.
"""

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

import dddcl.runner as runner
from dddcl.data.splits import get_or_create_split

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "experiment"))
sys.path.insert(0, str(TOOLS / "analysis"))
from noise_batch_ratio import batch_counts, noise_share  # noqa: E402
from noise_difficulty import hardness_positions  # noqa: E402
from noise_generate import NOISE_FUNCTIONS, RAW_CONFIG, SHARPNESS, SPLIT_CONFIG, TAIL_FRACTION  # noqa: E402
from noise_run import CONFIG_PATH, NOISE_RATES, variant_config  # noqa: E402

DATASET = "liver"
SEEDS = range(30)
STRATEGIES = ["no_curriculum", "ddcl_density", "ddcl_point"]
DDCL = STRATEGIES[1:]
ORDERS = ["reversed", "permuted"]
ORDER_RATES = [0.0, 0.20, 0.30]
OUTPUT_DIR = Path("outputs/label_noise_liver30")
METRICS = ["test_balanced_accuracy", "test_accuracy", "test_macro_f1"]

_original_batches = runner.create_curriculum_batches
_original_prepare = runner.prepare_processed_split


def variants(rates):
    """Các cặp (loại nhiễu, mức); mức 0 chỉ xuất hiện một lần dưới tên `clean`."""
    noisy = [(n, r) for n in NOISE_FUNCTIONS for r in rates if r > 0]
    return ([("clean", 0.0)] if 0.0 in rates else []) + noisy


def run_location(base, noise_type, rate, strategy, seed, order):
    """
    Config và thư mục run của một ô.

    Tham số:
        base: config gốc.
        noise_type, rate: loại và mức nhiễu (`clean`, 0.0 cho nhãn sạch).
        strategy, seed: định danh run.
        order: `default`, `reversed` hoặc `permuted`.

    Trả về:
        (config, đường dẫn thư mục run).
    """
    cfg = variant_config(base, "ncar" if noise_type == "clean" else noise_type, rate)
    name = f"{noise_type}_{round(rate * 100):02d}"
    cfg["runs_dir"] = f"{OUTPUT_DIR.as_posix()}/{order}/{name}"
    cfg["tracking"]["run_suffix"] = f"liver30_{name}_{order}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], "liver30", f"order_{order}",
                               noise_type, f"noise{round(rate * 100):02d}"]
    return cfg, Path(cfg["runs_dir"]) / runner.full_run_id(cfg, DATASET, strategy, seed)


def reorder(batches, order, seed):
    """
    Đổi thứ tự các batch, không đổi thành phần của từng batch.

    Tham số:
        batches: batch theo thứ tự dễ -> khó.
        order: `reversed` (khó -> dễ) hoặc `permuted` (hoán vị cố định theo seed, giống nhau mọi epoch).
        seed: seed của run.

    Trả về:
        Danh sách batch theo thứ tự mới.
    """
    if order == "reversed":
        return list(batches)[::-1]
    return [batches[i] for i in np.random.RandomState([seed, 1]).permutation(len(batches))]


def run_job(job):
    """
    Chạy một run trong tiến trình con: bơm nhiễu vào nhãn train, đổi thứ tự batch nếu cần.

    Tham số:
        job: (config gốc, loại nhiễu, mức, chiến lược, seed, thứ tự batch).

    Trả về:
        run id.
    """
    base, noise_type, rate, strategy, seed, order = job
    cfg, path = run_location(base, noise_type, rate, strategy, seed, order)
    extra = {"batch_order": order, "torch_threads": 1}
    if noise_type != "clean":
        extra["label_noise"] = {"type": noise_type, "rate": rate, "seed": seed}
        if noise_type == "truncated":
            extra["label_noise"]["tail_fraction"] = TAIL_FRACTION
        if noise_type == "boundary":
            extra["label_noise"]["sharpness"] = SHARPNESS

    def prepare_with_noise(bundle, split):
        data = _original_prepare(bundle, split)
        y_noisy, _ = NOISE_FUNCTIONS[noise_type](np.asarray(data.X_train_raw), np.asarray(data.y_train), rate, seed)
        return dataclasses.replace(data, y_train=y_noisy)

    def reordered_batches(**kwargs):
        return reorder(_original_batches(**kwargs), order, seed)

    if noise_type != "clean":
        runner.prepare_processed_split = prepare_with_noise
    if order != "default":
        runner.create_curriculum_batches = reordered_batches
    try:
        runner.execute_single_run(raw_config=cfg, dataset_id=DATASET, strategy=strategy, seed=seed,
                                  runs_dir=cfg["runs_dir"], resume=True, extra_fields=extra)
    finally:
        runner.prepare_processed_split = _original_prepare
        runner.create_curriculum_batches = _original_batches
    return path.name


def all_jobs(base):
    """Danh sách run của phần A và phần B."""
    jobs = [(base, n, r, s, k, "default") for n, r in variants([0.0, *NOISE_RATES]) for s in STRATEGIES for k in SEEDS]
    jobs += [(base, n, r, s, k, o) for o in ORDERS for n, r in variants(ORDER_RATES) for s in DDCL for k in SEEDS]
    return jobs


def run_all(base, workers):
    """Chạy song song mọi run chưa hoàn thành."""
    jobs = [j for j in all_jobs(base) if not (run_location(*j)[1] / "status.json").is_file()]
    print(f"Số run cần chạy: {len(jobs)}", flush=True)
    # Sinh split trước để các tiến trình con không cùng ghi một file
    bundle = runner.get_dataset_bundle_smart(DATASET, RAW_CONFIG)
    for seed in SEEDS:
        get_or_create_split(bundle, seed, runner.resolve_split_spec(SPLIT_CONFIG), Path("outputs/splits"))

    failed, start = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {pool.submit(run_job, j): j for j in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:  # chạy lại script để thử lại
                failed.append((futures[future][1:], f"{type(exc).__name__}: {exc}"))
                print("FAILED", failed[-1], flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {(time.time() - start) / 60:.1f} min", flush=True)
    print(f"Xong. Số run lỗi: {len(failed)}")


def load_results(base):
    """Đọc metrics của mọi run, mỗi dòng một run; thiếu run nào thì báo lỗi."""
    rows = []
    for job in all_jobs(base):
        _, noise_type, rate, strategy, seed, order = job
        path = run_location(*job)[1]
        if not (path / "status.json").is_file():
            raise FileNotFoundError(f"Chưa xong: {path}")
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"noise_type": noise_type, "noise_rate": rate, "strategy": strategy, "seed": seed,
                     "order": order, **{m: metrics[m] for m in METRICS}})
    return pd.DataFrame(rows)


def paired_stats(differences):
    """
    Thống kê của một dãy chênh lệch theo cặp seed (đơn vị điểm phần trăm).

    Tham số:
        differences: mảng chênh lệch, mỗi phần tử một seed.

    Trả về:
        dict gồm trung bình, khoảng tin cậy 95% (t), số seed thắng/thua và p-value Wilcoxon.
    """
    x = 100 * np.asarray(differences, dtype=float)
    half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    p = wilcoxon(x).pvalue if np.any(np.abs(x) > 1e-9) else 1.0
    return {"mean": x.mean(), "ci_low": x.mean() - half, "ci_high": x.mean() + half,
            "win": int((x > 1e-9).sum()), "loss": int((x < -1e-9).sum()), "p": p}


def holm(p_values):
    """Hiệu chỉnh Holm cho một họ p-value; trả về mảng cùng thứ tự."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def compare(results):
    """
    Lập hai bảng so sánh theo cặp seed.

    Tham số:
        results: bảng từ `load_results`.

    Trả về:
        (bảng A: DDCL trừ no_curriculum và phần thay đổi so với mốc sạch,
         bảng B: thứ tự batch mới trừ thứ tự gốc và phần thay đổi so với mốc sạch).
        Cột `p_holm` hiệu chỉnh trong từng họ (một chỉ số, một đại lượng).
    """
    a_rows, b_rows = [], []
    for metric in METRICS:
        w = results.pivot_table(index="seed", columns=["order", "noise_type", "noise_rate", "strategy"], values=metric)

        def value(order, noise_type, rate, strategy):
            return w[(order, noise_type, rate, strategy)].to_numpy()

        for strategy in DDCL:
            for noise_type, rate in variants([0.0, *NOISE_RATES]):
                key = {"metric": metric, "strategy": strategy, "noise_type": noise_type, "noise_rate": rate}
                gap = (value("default", noise_type, rate, strategy)
                       - value("default", noise_type, rate, "no_curriculum"))
                a_rows.append({**key, "quantity": "gap", **paired_stats(gap)})
                if noise_type != "clean":
                    clean_gap = (value("default", "clean", 0.0, strategy)
                                 - value("default", "clean", 0.0, "no_curriculum"))
                    a_rows.append({**key, "quantity": "gap_minus_clean_gap", **paired_stats(gap - clean_gap)})
            for order in ORDERS:
                for noise_type, rate in variants(ORDER_RATES):
                    key = {"metric": metric, "strategy": strategy, "order": order,
                           "noise_type": noise_type, "noise_rate": rate}
                    change = (value(order, noise_type, rate, strategy)
                              - value("default", noise_type, rate, strategy))
                    b_rows.append({**key, "quantity": "change", **paired_stats(change)})
                    if noise_type != "clean":
                        clean_change = (value(order, "clean", 0.0, strategy)
                                        - value("default", "clean", 0.0, strategy))
                        b_rows.append({**key, "quantity": "change_minus_clean_change",
                                       **paired_stats(change - clean_change)})
    tables = []
    for rows in (a_rows, b_rows):
        table = pd.DataFrame(rows)
        table["p_holm"] = table.groupby(["metric", "quantity"]).p.transform(holm)
        tables.append(table)
    return tables


def liver_batch_ratio():
    """Tỷ lệ nhiễu (%) theo số thứ tự batch trên liver, 30 seed (không huấn luyện)."""
    split_spec = runner.resolve_split_spec(SPLIT_CONFIG)
    bundle = runner.get_dataset_bundle_smart(DATASET, RAW_CONFIG)
    frames = []
    for seed in SEEDS:
        data = runner.prepare_processed_split(
            bundle, get_or_create_split(bundle, seed, split_spec, Path("outputs/splits")))
        y = np.asarray(data.y_train)
        for noise_type, rate in variants(NOISE_RATES):
            y_noisy = NOISE_FUNCTIONS[noise_type](np.asarray(data.X_train_raw), y, rate, seed)[0]
            for strategy in STRATEGIES:
                positions = hardness_positions(data, y_noisy, strategy, seed)
                frames.append(batch_counts(positions, y != y_noisy).assign(
                    noise_type=noise_type, noise_rate=rate, strategy=strategy, seed=seed))
    return noise_share(pd.concat(frames), ["noise_type", "noise_rate", "strategy", "batch"]).unstack("batch")


def report(base):
    """Ghi các bảng CSV và in tóm tắt."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results(base)
    results.to_csv(OUTPUT_DIR / "liver30_runs.csv", index=False)
    gap, order = compare(results)
    gap.to_csv(OUTPUT_DIR / "liver30_gap.csv", index=False)
    order.to_csv(OUTPUT_DIR / "liver30_order.csv", index=False)
    ratio = liver_batch_ratio()
    ratio.to_csv(OUTPUT_DIR / "liver30_batch_ratio.csv")

    pd.set_option("display.width", 200)
    print("\nTỷ lệ nhiễu (%) theo batch, liver, 30 seed")
    print(ratio.round(1).to_string())
    print("\nTrung bình (%) theo ô")
    means = results.groupby(["noise_type", "noise_rate", "order", "strategy"])[METRICS[:2]].mean()
    print((100 * means).round(2).to_string())
    metric = METRICS[0]
    for name, table in (("A", gap), ("B", order)):
        print(f"\nBảng {name}, {metric} (điểm %)")
        print(table[table.metric == metric].drop(columns="metric").round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Khảo sát nhiễu nhãn 30 seed trên liver")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-only", action="store_true", help="Chỉ tổng hợp kết quả đã có")
    args = parser.parse_args()
    base = runner.load_yaml_or_json_config(CONFIG_PATH)
    if not args.report_only:
        run_all(base, args.workers)
    report(base)


if __name__ == "__main__":
    main()
