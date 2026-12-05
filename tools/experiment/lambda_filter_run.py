"""
Ngưỡng tuyệt đối lambda của SPL có lọc được nhãn nhiễu NCAR không, và hỏng ở điều kiện nào.

Ba điều kiện được đo riêng trên từng run:
    (i)   lambda nằm giữa loss mẫu sạch và loss mẫu nhiễu;
    (ii)  mô hình chưa ghi nhớ nhãn nhiễu (AUC của loss từng mẫu khi phân biệt nhiễu / sạch);
    (iii) nhiễu gom vào cùng batch (độ phân tán của tỷ lệ nhiễu giữa các batch).
Cùng với đó là quyết định thật của SPL: tỷ lệ mẫu nhiễu và mẫu sạch bị loại ở các epoch chấm điểm,
và số lần mỗi nhóm được học trong cả 200 epoch.

Nhánh (arm): `self_paced` (thứ tự ngẫu nhiên), `sp_ddcl_density`, `sp_ddcl_point`, và `oracle`
(thứ tự `sp_ddcl_point` nhưng đẩy mọi mẫu nhiễu xuống cuối, tức điều kiện (iii) được thỏa tối đa;
chỉ dùng để chẩn đoán vì cần biết nhãn nào bị lật).

Hook chỉ đọc mô hình ở chế độ eval() nên không đổi quá trình huấn luyện. Không sửa src/.
Chạy từ thư mục gốc của repo (chạy lại cùng lệnh sẽ bỏ qua run đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/lambda_filter_run.py --check <thư mục tạm>
    .\\.venv\\Scripts\\python.exe tools/experiment/lambda_filter_run.py --workers 8
    .\\.venv\\Scripts\\python.exe tools/experiment/lambda_filter_run.py --report-only

Kết quả: `outputs/lambda_filter/<nhánh>_<mức>/<run_id>/filter.json`, `outputs/lambda_filter/summary.csv`
(mỗi dòng một run). W&B chạy offline.
"""

import argparse
import copy
import dataclasses
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import dddcl.runner as runner
from dddcl.training import loop

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noise_run  # noqa: E402

CONFIG_PATH = Path("configs/empirical/empirical_lambda_filter.yaml")
RATES = [0.0, 0.10, 0.20, 0.30]
# nhánh -> strategy dùng để huấn luyện
ARMS = {"self_paced": "self_paced", "sp_ddcl_density": "sp_ddcl_density", "sp_ddcl_point": "sp_ddcl_point",
        "oracle": "sp_ddcl_point"}
LAMBDAS = (0.4, 0.6)

_PREPARE_SPLIT = noise_run._original_prepare
_PREPARE_CURRICULUM = runner.prepare_curriculum_for_run
_EVALUATE = loop.evaluate_dataset
_STANDARD = loop.train_single_epoch_standard
_AUTHOR = loop.train_single_epoch_author_spl


def auc(score, positive):
    """
    Xác suất một mẫu dương có điểm cao hơn một mẫu âm (0,5 là ngẫu nhiên).

    Tham số:
        score: mảng điểm.
        positive: mảng bool cùng độ dài.

    Trả về:
        float, hoặc None nếu chỉ có một nhóm.
    """
    k, n = int(positive.sum()), len(positive)
    if k == 0 or k == n:
        return None
    return float((rankdata(score)[positive].sum() - k * (k + 1) / 2) / (k * (n - k)))


def epoch_stats(loss, noisy, batch_size):
    """
    Thống kê loss từng mẫu (đã xếp theo thứ tự curriculum) tại cuối một epoch.

    Tham số:
        loss: loss eval() của từng mẫu train, theo nhãn train (đã nhiễu).
        noisy: mảng bool, True nếu nhãn bị lật.
        batch_size: cỡ batch.

    Trả về:
        dict gồm loss trung bình hai nhóm, tỷ lệ mẫu nằm sai phía của từng lambda, AUC theo mẫu
        và loss trung bình của từng batch.
    """
    mean = lambda mask: float(loss[mask].mean()) if mask.any() else None  # noqa: E731
    row = {"loss_clean": mean(~noisy), "loss_noisy": mean(noisy), "auc_sample": auc(loss, noisy),
           "batch_loss": [float(loss[i:i + batch_size].mean()) for i in range(0, len(loss), batch_size)]}
    for lam in LAMBDAS:
        key = f"{round(lam * 10):02d}"
        row[f"clean_above_{key}"] = float((loss[~noisy] >= lam).mean())
        row[f"noisy_below_{key}"] = float((loss[noisy] < lam).mean()) if noisy.any() else None
    return row


def install_hooks(arm, batch_size):
    """
    Bọc các hàm của pipeline cho một run.

    Tham số:
        arm: khóa trong `ARMS`.
        batch_size: cỡ batch.

    Trả về:
        dict trạng thái, được điền trong lúc run chạy (`noisy`, `epochs`, `spl`).
    """
    state = {"epochs": [], "spl": []}

    def prepare_split(bundle, split):
        data = _PREPARE_SPLIT(bundle, split)
        state["y_clean"] = np.asarray(data.y_train).copy()
        return data

    def prepare_curriculum(**kwargs):
        result, train_X, y, ids = _PREPARE_CURRICULUM(**kwargs)
        flipped = dict(zip(kwargs["train_ids"], np.asarray(kwargs["train_y"]) != state["y_clean"]))
        if arm == "oracle":  # sắp ổn định: mẫu sạch trước, mẫu nhiễu sau
            result = dataclasses.replace(
                result, ordered_train_ids=sorted(result.ordered_train_ids, key=lambda i: bool(flipped[i])))
        position = {sid: k for k, sid in enumerate(ids)}
        order = [position[sid] for sid in result.ordered_train_ids]
        state["X"] = torch.as_tensor(np.asarray(train_X, dtype=np.float32)[order])
        state["y"] = torch.as_tensor(np.asarray(y)[order])
        state["noisy"] = np.array([flipped[sid] for sid in result.ordered_train_ids], dtype=bool)
        return result, train_X, y, ids

    def evaluate(model, X, y, num_classes=None):
        # train_dddcl_model gọi hàm này đúng một lần mỗi epoch (cho validation)
        output = _EVALUATE(model=model, X=X, y=y, num_classes=num_classes)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            loss = torch.cat([model.compute_loss(model(state["X"][i:i + batch_size]), state["y"][i:i + batch_size],
                                                 reduction="none")
                              for i in range(0, len(state["y"]), batch_size)]).numpy()
        model.train(was_training)
        state["epochs"].append(epoch_stats(loss, state["noisy"], batch_size))
        return output

    def count(batch_ids):
        """Số mẫu nhiễu và mẫu sạch trong các batch."""
        parts = [state["noisy"][b * batch_size:(b + 1) * batch_size] for b in batch_ids]
        noisy = int(sum(p.sum() for p in parts))
        return noisy, int(sum(len(p) for p in parts)) - noisy

    def standard(model, optimizer, batches):
        accounting = _STANDARD(model=model, optimizer=optimizer, batches=batches)
        noisy, clean = count([b.batch_id for b in batches])
        state["spl"].append({"kind": "warmup", "noisy_trained": noisy, "clean_trained": clean})
        return accounting

    def author(model, optimizer, batches, subset, current_lambda, lambda_max, lambda_growth):
        accounting, next_subset, next_lambda = _AUTHOR(
            model=model, optimizer=optimizer, batches=batches, subset=subset, current_lambda=current_lambda,
            lambda_max=lambda_max, lambda_growth=lambda_growth)
        trained = list(subset) if subset is not None else [b.batch_id for b in batches]
        noisy, clean = count(trained)
        row = {"kind": "subset" if subset is not None else "full", "noisy_trained": noisy, "clean_trained": clean,
               "lambda": current_lambda}
        if subset is None:
            rejected = accounting.hard_batch_ids
            row["noisy_rejected"], row["clean_rejected"] = count(rejected)
            row["n_rejected"], row["n_batches"] = len(rejected), len(batches)
        state["spl"].append(row)
        return accounting, next_subset, next_lambda

    noise_run._original_prepare = prepare_split
    runner.prepare_curriculum_for_run = prepare_curriculum
    loop.evaluate_dataset = evaluate
    loop.train_single_epoch_standard = standard
    loop.train_single_epoch_author_spl = author
    return state


def remove_hooks():
    """Trả các hàm đã bọc về bản gốc."""
    noise_run._original_prepare = _PREPARE_SPLIT
    runner.prepare_curriculum_for_run = _PREPARE_CURRICULUM
    loop.evaluate_dataset = _EVALUATE
    loop.train_single_epoch_standard = _STANDARD
    loop.train_single_epoch_author_spl = _AUTHOR


def variant_config(base, arm, rate):
    """Config của một (nhánh, mức nhiễu): `runs_dir`, `run_suffix` và tag riêng."""
    cfg = copy.deepcopy(base)
    name = f"{arm}_{round(rate * 100):02d}"
    cfg["runs_dir"] = f"{base['runs_dir']}/{name}"
    cfg["tracking"]["run_suffix"] = f"lf_{name}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], arm, f"noise{round(rate * 100):02d}"]
    return cfg


def build_jobs(base):
    """Mọi (nhánh, mức, dataset, seed); nhánh `oracle` bỏ mức 0 vì trùng `sp_ddcl_point`."""
    return [(arm, rate, dataset, seed) for arm in ARMS for rate in RATES for dataset in base["datasets"]
            for seed in base["seeds"] if not (arm == "oracle" and rate == 0)]


def run_path(base, arm, rate, dataset, seed):
    """Thư mục của một run."""
    cfg = variant_config(base, arm, rate)
    return Path(cfg["runs_dir"]) / runner.full_run_id(cfg, dataset, ARMS[arm], seed)


def run_one(base, arm, rate, dataset, seed):
    """
    Chạy một run nếu chưa xong và ghi `filter.json`.

    Trả về:
        True nếu vừa huấn luyện.
    """
    torch.set_num_threads(1)
    cfg = variant_config(base, arm, rate)
    path = run_path(base, arm, rate, dataset, seed)
    output = path / "filter.json"
    if (path / "status.json").is_file() and output.is_file():
        return False
    if path.exists():
        shutil.rmtree(path)  # run dở dang của chính thí nghiệm này: chạy lại từ đầu
    state = install_hooks(arm, cfg["batch_size"])
    try:
        noise_run.run_noisy(cfg, dataset, ARMS[arm], seed, "ncar", rate)
    finally:
        remove_hooks()
    assert len(state["epochs"]) == len(state["spl"]) == cfg["epochs"], f"{path.name}: thiếu epoch"
    noisy, size = state["noisy"], cfg["batch_size"]
    record = {"arm": arm, "rate": rate, "dataset": dataset, "seed": seed,
              "n_noisy": int(noisy.sum()), "n_clean": int((~noisy).sum()),
              "batch_noise": [float(noisy[i:i + size].mean()) for i in range(0, len(noisy), size)],
              "batch_size_each": [len(noisy[i:i + size]) for i in range(0, len(noisy), size)],
              "epochs": state["epochs"], "spl": state["spl"]}
    output.write_text(json.dumps(record), encoding="utf-8")
    return True


def summarize_run(record, metrics, warmup):
    """
    Rút một run thành một dòng số liệu.

    Tham số:
        record: nội dung `filter.json`.
        metrics: nội dung `metrics.json`.
        warmup: số epoch warm-up.

    Trả về:
        dict một dòng của `summary.csv`.
    """
    end_warmup, last = record["epochs"][warmup - 1], record["epochs"][-1]
    share, sizes = np.array(record["batch_noise"]), np.array(record["batch_size_each"])
    overall = record["n_noisy"] / sizes.sum()
    full = [e for e in record["spl"] if e["kind"] == "full"]
    after = record["spl"][warmup:]
    ratio = lambda a, b: a / b if b else np.nan  # noqa: E731
    row = {k: record[k] for k in ("arm", "rate", "dataset", "seed", "n_noisy", "n_clean")}
    # (iii): độ lệch chuẩn của tỷ lệ nhiễu giữa các batch, chia cho giá trị kỳ vọng nếu xếp ngẫu nhiên
    expected = np.sqrt(np.mean(overall * (1 - overall) / sizes))
    row["concentration"] = ratio(np.sqrt(np.average((share - overall) ** 2, weights=sizes)), expected)
    for name, stats in (("warm", end_warmup), ("last", last)):
        for key in ("loss_clean", "loss_noisy", "auc_sample", "clean_above_04", "noisy_below_04",
                    "clean_above_06", "noisy_below_06"):
            row[f"{name}_{key}"] = stats[key]
        batch_loss = np.array(stats["batch_loss"])
        row[f"{name}_corr_batch"] = (float(np.corrcoef(batch_loss, share)[0, 1])
                                     if share.std() > 0 and batch_loss.std() > 0 else np.nan)
    # quyết định thật của SPL, gộp các epoch chấm điểm (full)
    for group, total in (("noisy", record["n_noisy"]), ("clean", record["n_clean"])):
        row[f"{group}_rejected"] = ratio(sum(e[f"{group}_rejected"] for e in full), total * len(full))
        row[f"{group}_exposure"] = ratio(sum(e[f"{group}_trained"] for e in after), total * len(after))
    row["n_full_epochs"] = len(full)
    row["full_none_rejected"] = ratio(sum(e["n_rejected"] == 0 for e in full), len(full))
    row["full_all_rejected"] = ratio(sum(e["n_rejected"] == e["n_batches"] for e in full), len(full))
    row["test_balanced_accuracy"] = metrics["test_balanced_accuracy"]
    row["test_accuracy"] = metrics["test_accuracy"]
    return row


def report(base):
    """Gom mọi run đã xong vào `summary.csv` và in bảng trung bình theo (nhánh, mức, dataset)."""
    rows = []
    for arm, rate, dataset, seed in build_jobs(base):
        path = run_path(base, arm, rate, dataset, seed)
        if not ((path / "status.json").is_file() and (path / "filter.json").is_file()):
            continue
        record = json.loads((path / "filter.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        rows.append(summarize_run(record, metrics, base["spl"]["warmup_epochs"]))
    table = pd.DataFrame(rows)
    output = Path(base["runs_dir"])
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "summary.csv", index=False)
    print(f"Số run: {len(table)} / {len(build_jobs(base))}")
    mean = table.drop(columns="seed").groupby(["dataset", "rate", "arm"]).mean()
    pd.set_option("display.width", 250)
    for title, columns in (
            ("(i) cuối warm-up", ["warm_loss_clean", "warm_loss_noisy", "warm_clean_above_04",
                                  "warm_noisy_below_04", "warm_clean_above_06", "warm_noisy_below_06"]),
            ("(ii) ghi nhớ", ["warm_auc_sample", "last_auc_sample", "last_loss_noisy", "last_noisy_below_06"]),
            ("(iii) gom nhiễu", ["concentration", "warm_corr_batch"]),
            ("quyết định SPL", ["noisy_rejected", "clean_rejected", "noisy_exposure", "clean_exposure",
                                "n_full_epochs", "full_none_rejected", "full_all_rejected",
                                "test_balanced_accuracy"])):
        print(f"\n== {title}")
        print(mean[columns].round(3).to_string())


def check(base, scratch):
    """Kiểm chứng: có hook và không hook cho `test_loss` trùng khít (nhánh không phải oracle)."""
    for arm in ("self_paced", "sp_ddcl_point"):
        cfg = variant_config(base, arm, 0.2)
        cfg["tracking"]["mode"] = "disabled"
        losses = []
        for name, hooked in (("plain", False), ("hooked", True)):
            cfg["runs_dir"] = f"{scratch}/{arm}_{name}"
            if hooked:
                install_hooks(arm, cfg["batch_size"])
            try:
                result = noise_run.run_noisy(cfg, "haberman", ARMS[arm], 0, "ncar", 0.2)
            finally:
                remove_hooks()
            losses.append((result["test_loss"], result["total_optimizer_steps"]))
        print(arm, losses, "KHỚP" if losses[0] == losses[1] else "LỆCH")


def main():
    parser = argparse.ArgumentParser(description="Ngưỡng lambda tuyệt đối dưới nhiễu NCAR")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", metavar="THU_MUC_TAM")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    base = runner.load_yaml_or_json_config(CONFIG_PATH)
    if args.check:
        check(base, args.check)
        return
    if not args.report_only:
        jobs = build_jobs(base)
        for arm in ARMS:
            for rate in RATES:
                runner.validate_matrix_config(variant_config(base, arm, rate))
        failed, start = [], time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, base, *job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    future.result()
                except Exception as exc:  # chạy tiếp các run còn lại; chạy lại script để thử lại
                    failed.append(futures[future])
                    print(f"{futures[future]} FAILED: {type(exc).__name__}: {exc}", flush=True)
                if i % 100 == 0:
                    print(f"[{i}/{len(jobs)}] {(time.time() - start) / 60:.1f} min", flush=True)
        print(f"Xong. Số run lỗi: {len(failed)}")
    report(base)


if __name__ == "__main__":
    main()
