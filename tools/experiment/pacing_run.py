"""
Thêm hàm pacing g(i) cho DDCL-Point và DDCL-Density, giữ nguyên số lần cập nhật của bản không pacing.

Lượt i (i = 1..200) chỉ được học trên g(i) phần mẫu dễ nhất của thứ tự curriculum, với
g(i) = min(1, 0.2 * 1.5 ** ((i - 1) // 10)): 20% -> 30% -> 45% -> 67,5% -> 100% từ lượt 41.
Mỗi lượt có đúng số lần cập nhật của một epoch cũ (S = ceil(N / 32)): các batch của phần đầu thứ tự được
học quay vòng, không xáo. Khi g(i) = 100% một lượt trùng hệt một epoch cũ.
`no_curriculum` (hoán vị ngẫu nhiên cố định) chạy cùng g(i) làm đối chứng thứ tự ngẫu nhiên.

Điều kiện nhãn: sạch, và nhiễu ngẫu nhiên (NCAR) 10% trên train. Mốc không pacing lấy từ
`outputs/geometry_score` (sạch) và `outputs/label_noise/ncar_10` (nhiễu; seed còn thiếu được script chạy thêm).

Chạy từ thư mục gốc của repo (chạy lại cùng lệnh sẽ bỏ qua run đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/pacing_run.py --check <thư mục tạm>   # g(i) = 1 phải trùng mốc
    .\\.venv\\Scripts\\python.exe tools/experiment/pacing_run.py
    .\\.venv\\Scripts\\python.exe tools/experiment/pacing_run.py --report-only

Kết quả: `outputs/pacing/<điều kiện>/<run_id>/`, `outputs/pacing/results.csv`, `outputs/pacing/paired.csv`.
"""

import argparse
import copy
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

import dddcl.runner as runner
from dddcl.training.loop import BatchData, evaluate_dataset, train_single_epoch_standard

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noise_run  # noqa: E402

CONFIG_PATH = Path("configs/empirical/empirical_pacing.yaml")
PACING = {"function": "fixed_exponential", "start": 0.2, "inc": 1.5, "step_length": 10}
# điều kiện nhãn -> (loại nhiễu, mức nhiễu), None = nhãn sạch
CONDITIONS = {"clean": None, "ncar_10": ("ncar", 0.10)}
CLEAN_DIR, CLEAN_SUFFIX = noise_run.CLEAN_DIR, noise_run.CLEAN_SUFFIX
METRICS = ["test_accuracy", "test_balanced_accuracy", "test_macro_f1", "last_epoch_val_accuracy"]
RANDOM = "no_curriculum"

_original_train = runner.train_dddcl_model


def pool_fraction(round_index, start=PACING["start"], inc=PACING["inc"], step_length=PACING["step_length"]):
    """
    Hàm pacing g(i): tỷ lệ mẫu dễ nhất được phép học ở lượt i (tăng theo bậc, cấp số nhân).

    Tham số:
        round_index: số thứ tự lượt, bắt đầu từ 1.
        start: tỷ lệ ở bậc đầu.
        inc: hệ số nhân khi sang bậc mới.
        step_length: số lượt của một bậc.

    Trả về:
        Tỷ lệ trong (0, 1].
    """
    return min(1.0, start * inc ** ((round_index - 1) // step_length))


def prefix_batches(batches, size):
    """
    Cắt `size` mẫu đầu của thứ tự curriculum, giữ nguyên ranh giới batch.

    Tham số:
        batches: các batch của toàn bộ tập train theo thứ tự curriculum.
        size: số mẫu của pool, 1 <= size <= tổng số mẫu.

    Trả về:
        Danh sách batch của pool; batch cuối có thể bị cắt ngắn.
    """
    batch_size = len(batches[0].sample_ids)
    full, remainder = divmod(size, batch_size)
    pool = list(batches[:full])
    if remainder:
        last = batches[full]
        pool.append(BatchData(full, last.sample_ids[:remainder], last.X[:remainder], last.y[:remainder]))
    return pool


def train_paced(model, optimizer, batches, strategy, epochs, X_val=None, y_val=None, num_classes=None,
                tracker=None, shuffle_seed=None, start=PACING["start"], **_unused):
    """
    Vòng huấn luyện có pacing, thay cho `train_dddcl_model` với các chiến lược không SPL.

    Mỗi lượt thực hiện đúng `len(batches)` lần cập nhật trên các batch của pool, lấy quay vòng. Con trỏ quay
    vòng được giữ qua các lượt khi pool không đổi và đặt lại khi pool lớn lên.

    Tham số:
        model, optimizer: mô hình và bộ tối ưu.
        batches: batch của toàn bộ tập train theo thứ tự curriculum.
        strategy: chiến lược không SPL.
        epochs: số lượt.
        X_val, y_val, num_classes: tập validation, chỉ để theo dõi.
        tracker: nơi ghi số liệu từng lượt.
        shuffle_seed: phải là None (pacing giữ thứ tự cố định).
        start: tỷ lệ pool ở bậc đầu; 1.0 tắt pacing (dùng để kiểm chứng).

    Trả về:
        (model, history), cùng dạng với `train_dddcl_model`; mỗi bản ghi thêm `pool_size`, `pool_fraction`
        và `pool_class_share` (tỷ lệ từng lớp trong pool theo nhãn train).
    """
    if "self_paced" in strategy or strategy.startswith("sp_") or shuffle_seed is not None:
        raise ValueError(f"pacing chỉ dùng cho thứ tự cố định không SPL, nhận strategy={strategy!r}")
    steps_per_round = len(batches)
    n_samples = sum(len(b.sample_ids) for b in batches)
    history, total_steps, total_exposures = [], 0, 0
    pool, pool_size, cursor = [], 0, 0
    for round_index in range(1, epochs + 1):
        fraction = pool_fraction(round_index, start=start)
        size = min(n_samples, math.ceil(fraction * n_samples - 1e-9))
        if size != pool_size:
            pool, pool_size, cursor = prefix_batches(batches, size), size, 0
            counts = torch.bincount(torch.cat([b.y for b in pool]).long(), minlength=num_classes or 0)
            class_share = [round(c / pool_size, 4) for c in counts.tolist()]
        round_batches = [pool[(cursor + j) % len(pool)] for j in range(steps_per_round)]
        cursor = (cursor + steps_per_round) % len(pool)

        accounting = train_single_epoch_standard(model=model, optimizer=optimizer, batches=round_batches)
        total_steps += accounting.optimizer_steps
        total_exposures += accounting.sample_exposures
        val_loss, val_metrics = evaluate_dataset(model=model, X=X_val, y=y_val, num_classes=num_classes)
        record = {
            "epoch": round_index,
            "train_loss": accounting.pass1_loss,  # trung bình loss các bước của lượt, chỉ trên pool
            "val_loss": val_loss,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "optimizer_steps": accounting.optimizer_steps,
            "total_optimizer_steps": total_steps,
            "sample_exposures": accounting.sample_exposures,
            "total_sample_exposures": total_exposures,
            "pool_size": pool_size,
            "pool_fraction": fraction,
            "pool_class_share": class_share,
            "duration_seconds": accounting.duration_seconds,
        }
        history.append(record)
        if tracker is not None:
            tracker.log_epoch(record)
    return model, history


def condition_config(base, condition):
    """
    Config của các run có pacing ở một điều kiện nhãn.

    Tham số:
        base: config gốc đọc từ YAML.
        condition: khóa trong `CONDITIONS`.

    Trả về:
        Bản sao của `base` với `runs_dir`, `run_suffix` và tag riêng.
    """
    cfg = copy.deepcopy(base)
    cfg["runs_dir"] = f"{base['runs_dir']}/{condition}"
    cfg["tracking"]["run_suffix"] = f"pacing_{condition}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], condition]
    return cfg


def run_paced(cfg, condition, dataset, strategy, seed, runs_dir=None, start=PACING["start"]):
    """
    Chạy một run có pacing qua `runner.execute_single_run`.

    Hàm tạm thay `runner.train_dddcl_model` bằng `train_paced`; nhiễu nhãn (nếu có) bơm bằng `noise_run.run_noisy`.

    Tham số:
        cfg: config của điều kiện.
        condition: khóa trong `CONDITIONS`.
        dataset, strategy, seed: định danh run.
        runs_dir: thư mục ghi run (mặc định `cfg["runs_dir"]`).
        start: tỷ lệ pool ở bậc đầu.

    Trả về:
        dict metrics của run.
    """
    cfg = copy.deepcopy(cfg)
    cfg["runs_dir"] = str(runs_dir or cfg["runs_dir"])
    pacing_fields = {**PACING, "start": start, "batches": "cyclic_prefix"}
    runner.train_dddcl_model = functools.partial(train_paced, start=start)
    original_execute = runner.execute_single_run

    def execute_with_pacing(**kwargs):
        kwargs["extra_fields"] = {**(kwargs.get("extra_fields") or {}), "pacing": pacing_fields}
        return original_execute(**kwargs)

    runner.execute_single_run = execute_with_pacing
    try:
        noise = CONDITIONS[condition]
        if noise is None:
            return runner.execute_single_run(raw_config=cfg, dataset_id=dataset, strategy=strategy, seed=seed,
                                             runs_dir=cfg["runs_dir"])
        return noise_run.run_noisy(cfg, dataset, strategy, seed, *noise)
    finally:
        runner.execute_single_run = original_execute
        runner.train_dddcl_model = _original_train


def baseline_location(condition):
    """
    Thư mục và hậu tố run id của mốc không pacing ở một điều kiện nhãn.

    Tham số:
        condition: khóa trong `CONDITIONS`.

    Trả về:
        (Path thư mục chứa run, hậu tố run id).
    """
    if CONDITIONS[condition] is None:
        return CLEAN_DIR, CLEAN_SUFFIX
    cfg = noise_run.variant_config(runner.load_yaml_or_json_config(noise_run.CONFIG_PATH), *CONDITIONS[condition])
    return Path(cfg["runs_dir"]), cfg["tracking"]["run_suffix"]


def completed(path):
    """True nếu thư mục run đã có `status.json`."""
    return (Path(path) / "status.json").is_file()


def build_jobs(base):
    """
    Liệt kê mọi run cần có: mốc nhiễu còn thiếu (không pacing) trước, rồi các run có pacing.

    Tham số:
        base: config gốc.

    Trả về:
        Danh sách (thư mục run, hàm chạy run). Mốc sạch phải có sẵn, nếu thiếu thì báo lỗi.
    """
    matrix = [(d, s, k) for d in base["datasets"] for s in base["strategies"] for k in base["seeds"]]
    jobs = []
    for condition, noise in CONDITIONS.items():
        directory, suffix = baseline_location(condition)
        for dataset, strategy, seed in matrix:
            path = directory / f"{dataset}_{strategy}_s{seed}_{suffix}"
            if completed(path):
                continue
            if noise is None:
                raise FileNotFoundError(f"thiếu mốc sạch {path}")
            noisy_cfg = noise_run.variant_config(runner.load_yaml_or_json_config(noise_run.CONFIG_PATH), *noise)
            jobs.append((path, functools.partial(noise_run.run_noisy, noisy_cfg, dataset, strategy, seed, *noise)))
    for condition in CONDITIONS:
        cfg = condition_config(base, condition)
        runner.validate_matrix_config(cfg)
        for dataset, strategy, seed in matrix:
            path = Path(cfg["runs_dir"]) / runner.full_run_id(cfg, dataset, strategy, seed)
            if not completed(path):
                jobs.append((path, functools.partial(run_paced, cfg, condition, dataset, strategy, seed)))
    return jobs


def run_all(base):
    """Chạy mọi run còn thiếu."""
    jobs = build_jobs(base)
    failed, start = [], time.time()
    for i, (path, job) in enumerate(jobs, 1):
        try:
            result = job()
        except Exception as exc:  # chạy tiếp các run còn lại; chạy lại script để thử lại
            failed.append(path.name)
            print(f"[{i}/{len(jobs)}] {path.name} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        print(f"[{i}/{len(jobs)}] {path.name} acc={result['test_accuracy']:.4f} "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
    print(f"Xong. Số run lỗi: {len(failed)}")
    for run_id in failed:
        print("  ", run_id)


def check(base, scratch):
    """
    Kiểm chứng: pacing với g(i) = 1 phải cho `test_loss` trùng khít mốc sạch không pacing.

    Tham số:
        base: config gốc.
        scratch: thư mục tạm để ghi run kiểm chứng.
    """
    cfg = condition_config(base, "clean")
    cfg["tracking"]["mode"] = "disabled"
    directory, suffix = baseline_location("clean")
    for dataset in base["datasets"]:
        for strategy in base["strategies"]:
            result = run_paced(cfg, "clean", dataset, strategy, 0, runs_dir=Path(scratch) / "check", start=1.0)
            baseline = json.loads((directory / f"{dataset}_{strategy}_s0_{suffix}" / "metrics.json")
                                  .read_text(encoding="utf-8"))
            same = (result["test_loss"] == baseline["test_loss"]
                    and result["total_optimizer_steps"] == baseline["total_optimizer_steps"])
            print(f"{dataset:7s} {strategy:14s} test_loss {result['test_loss']:.10f} vs {baseline['test_loss']:.10f} "
                  f"steps {result['total_optimizer_steps']} vs {baseline['total_optimizer_steps']} "
                  f"{'KHỚP' if same else 'LỆCH'}")


def collect(base):
    """
    Gom metrics của mốc và các run pacing, đồng thời kiểm tra số lần cập nhật bằng nhau theo cặp.

    Tham số:
        base: config gốc.

    Trả về:
        DataFrame mỗi dòng một run; cột `pacing` phân biệt hai nhóm.
    """
    rows = []
    for condition in CONDITIONS:
        cfg = condition_config(base, condition)
        sources = [(False, *baseline_location(condition)),
                   (True, Path(cfg["runs_dir"]), cfg["tracking"]["run_suffix"])]
        for pacing, directory, suffix in sources:
            for dataset in base["datasets"]:
                for strategy in base["strategies"]:
                    for seed in base["seeds"]:
                        path = directory / f"{dataset}_{strategy}_s{seed}_{suffix}"
                        if not completed(path):
                            continue
                        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                        rows.append({"condition": condition, "dataset": dataset, "strategy": strategy, "seed": seed,
                                     "pacing": pacing, **{m: metrics[m] for m in METRICS},
                                     "total_optimizer_steps": metrics["total_optimizer_steps"],
                                     "total_sample_exposures": metrics["total_sample_exposures"]})
    results = pd.DataFrame(rows)
    steps = results.groupby(["condition", "dataset", "strategy", "seed"]).total_optimizer_steps.nunique()
    if (steps != 1).any():
        raise AssertionError(f"số lần cập nhật khác nhau giữa mốc và pacing:\n{steps[steps != 1]}")
    return results


def holm(p_values):
    """Hiệu chỉnh Holm cho một họ p-value (mảng một chiều), trả về mảng cùng thứ tự."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted, running = np.empty_like(p_values), 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def paired_row(a, b):
    """
    Chênh lệch ghép cặp theo seed giữa hai nhóm run.

    Tham số:
        a, b: Series chỉ mục theo seed.

    Trả về:
        dict gồm số cặp, trung bình hai nhóm, chênh lệch a - b (điểm %), nửa độ rộng khoảng tin cậy 95%
        (phân phối t) và p-value Wilcoxon.
    """
    pair = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    diff = 100 * (pair.a - pair.b)
    n = len(diff)
    half = student_t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)
    return {"n": n, "mean_a": 100 * pair.a.mean(), "mean_b": 100 * pair.b.mean(), "diff": diff.mean(),
            "ci95_half": half, "n_higher": int((diff > 1e-9).sum()), "n_lower": int((diff < -1e-9).sum()), "p": p}


def compare(results):
    """
    Hai họ so sánh: pacing - không pacing (cùng chiến lược), và DDCL có pacing - ngẫu nhiên có pacing.

    Tham số:
        results: bảng từ `collect`.

    Trả về:
        DataFrame; `p_holm` hiệu chỉnh trong từng (họ so sánh, chỉ số).
    """
    rows = []
    for metric in METRICS:
        series = results.set_index(["condition", "dataset", "strategy", "pacing", "seed"])[metric].sort_index()
        for (condition, dataset, strategy), _ in results.groupby(["condition", "dataset", "strategy"]):
            key = (condition, dataset, strategy)
            base = {"metric": metric, "condition": condition, "dataset": dataset, "strategy": strategy}
            rows.append({"comparison": "pacing_vs_none", **base,
                         **paired_row(series.loc[(*key, True)], series.loc[(*key, False)])})
            if strategy != RANDOM:
                rows.append({"comparison": "ddcl_vs_random_paced", **base,
                             **paired_row(series.loc[(*key, True)], series.loc[(condition, dataset, RANDOM, True)])})
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(["comparison", "metric"]).p.transform(holm)
    return table


def report(base):
    """Ghi `results.csv`, `paired.csv` và in bảng so sánh."""
    results = collect(base)
    table = compare(results)
    output = Path(base["runs_dir"])
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "results.csv", index=False)
    table.to_csv(output / "paired.csv", index=False)
    print(results.groupby("pacing").size().rename("số run").to_string())
    exposures = results.groupby(["dataset", "pacing"]).total_sample_exposures.mean()
    print("\nTổng số lượt mẫu được học (trung bình):\n" + exposures.round(0).to_string())
    for comparison, part in table.groupby("comparison", sort=False):
        for metric in METRICS:
            print(f"\n== {comparison} | {metric} (điểm %)")
            print(part[part.metric == metric].drop(columns=["comparison", "metric"]).round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Thực nghiệm hàm pacing cho DDCL")
    parser.add_argument("--check", metavar="THU_MUC_TAM", help="Chỉ kiểm chứng g(i) = 1 trùng mốc không pacing")
    parser.add_argument("--report-only", action="store_true", help="Chỉ tổng hợp kết quả đã có")
    args = parser.parse_args()
    base = runner.load_yaml_or_json_config(CONFIG_PATH)
    if args.check:
        check(base, args.check)
        return
    if not args.report_only:
        run_all(base)
    report(base)


if __name__ == "__main__":
    main()
