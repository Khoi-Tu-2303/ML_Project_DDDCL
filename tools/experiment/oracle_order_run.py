"""
Học theo thứ tự độ khó đo bằng mạng No Curriculum, so với thứ tự DDCL và không curriculum.

Bước 1, chấm độ khó (chỉ dùng train của seed): chia train thành 10 fold phân tầng, huấn luyện mạng
No Curriculum (xáo mỗi epoch) trên 9 fold, lấy 1 - p(nhãn đúng) của fold còn lại; lặp 3 lần với cách chia và
khởi tạo khác nhau rồi lấy trung bình. Validation và test không tham gia.

Bước 2, huấn luyện trên toàn bộ train với sáu thứ tự (cùng split, cùng khởi tạo theo seed):
    nc_shuffle    No Curriculum, xáo lại mỗi epoch
    nc_fixed      No Curriculum, một thứ tự ngẫu nhiên cố định
    oracle_easy   dễ -> khó theo độ khó ở bước 1, batch cố định
    oracle_hard   khó -> dễ (đối chứng chiều), batch cố định
    ddcl_point    thứ tự DDCL Point, SMOTE tắt
    ddcl_density  thứ tự DDCL Density, SMOTE tắt

Ngoài trace thường lệ, mỗi epoch ghi thêm `train_eval_loss`: loss trên toàn bộ train ở chế độ eval, đo sau
epoch, để so được đường loss giữa các thứ tự. Mọi run chạy torch 1 luồng. Chạy từ thư mục gốc (chạy lại
cùng lệnh sẽ bỏ qua phần đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_run.py --workers 8
    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_run.py --report-only

Kết quả trong `outputs/oracle_order/`: scores/, <biến thể>/ (run), runs.csv, summary.csv, paired.csv,
curves.csv, order_stats.csv, figures/.
"""

import argparse
import copy
import dataclasses
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import dddcl.runner as runner  # noqa: E402
from dddcl.data.splits import get_or_create_split  # noqa: E402
from dddcl.tracking import ExperimentTracker  # noqa: E402
from dddcl.training import loop  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_liver30 import holm, paired_stats  # noqa: E402

CONFIG_PATH = "configs/empirical/empirical_oracle_order.yaml"
DATASET = "clean1"
SEEDS = range(30)
FOLDS, REPEATS = 10, 3
OUT = Path("outputs/oracle_order")
# biến thể -> (strategy của pipeline, giá trị train_order.no_curriculum, chiều sắp theo độ khó)
VARIANTS = {
    "nc_shuffle": ("no_curriculum", "shuffle", None),
    "nc_fixed": ("no_curriculum", "default", None),
    "oracle_easy": ("no_curriculum", "default", "easy"),
    "oracle_hard": ("no_curriculum", "default", "hard"),
    "ddcl_point": ("ddcl_point", "default", None),
    "ddcl_density": ("ddcl_density", "default", None),
}
# biến thể -> (tên hiển thị, màu, kiểu nét)
STYLES = {
    "nc_shuffle": ("No Curriculum (xáo mỗi epoch)", "#8a8a8a", "-"),
    "nc_fixed": ("No Curriculum (thứ tự cố định)", "#191919", "--"),
    "oracle_easy": ("Độ khó từ mạng: dễ → khó", "#257de0", "-"),
    "oracle_hard": ("Độ khó từ mạng: khó → dễ", "#f47230", "-"),
    "ddcl_point": ("DDCL Point", "#00b894", "-"),
    "ddcl_density": ("DDCL Density", "#6a4ce2", "-"),
}
METRICS = ["test_accuracy", "test_balanced_accuracy", "test_macro_f1", "test_loss"]

_original_batches = runner.create_curriculum_batches
_original_evaluate = loop.evaluate_dataset
_original_tracker = runner.ExperimentTracker


def load_data(base: dict, seed: int):
    """Bundle và dữ liệu đã tiền xử lý của một seed."""
    bundle = runner.get_dataset_bundle_smart(DATASET, base)
    split = get_or_create_split(bundle, seed, runner.resolve_split_spec(base.get("split")), Path("outputs/splits"))
    return bundle, runner.prepare_processed_split(bundle, split)


def score_seed(base: dict, seed: int) -> str:
    """
    Chấm độ khó ngoài mẫu cho mọi mẫu train của một seed và ghi `scores/seed_<n>.csv`.

    Tham số:
        base: config gốc.
        seed: seed của split.

    Trả về:
        Tên file đã ghi.
    """
    path = OUT / "scores" / f"seed_{seed}.csv"
    bundle, data = load_data(base, seed)
    X = torch.from_numpy(np.asarray(data.X_train_scaled, dtype=np.float32))
    y = np.asarray(data.y_train).astype(int)
    ids = list(data.train_ids)
    layers = runner.resolve_run_settings(base, DATASET, "no_curriculum")["arch_layers"]
    difficulty = np.zeros((REPEATS, len(y)))
    for repeat in range(REPEATS):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=1000 * seed + repeat)
        for fold, (fit, held) in enumerate(folds.split(np.zeros(len(y)), y)):
            model_seed = 100000 + 1000 * seed + 100 * repeat + fold
            torch.manual_seed(model_seed)
            model = runner.create_layerwise_mlp(X.shape[1], bundle.n_classes, layers, seed=model_seed)
            optimizer = runner.build_optimizer(model.parameters(), base["optimizer"])
            batches = [loop.BatchData(b, [ids[i] for i in part], X[part], torch.from_numpy(y[part]))
                       for b, part in enumerate(np.array_split(fit, range(base["batch_size"], len(fit),
                                                                          base["batch_size"])))]
            loop.train_dddcl_model(model, optimizer, batches, "no_curriculum", base["epochs"], shuffle_seed=model_seed)
            model.eval()
            with torch.no_grad():
                logits = model(X[held]).double()
            if logits.shape[1] == 1:
                # sigmoid(-z) thay cho 1 - sigmoid(z): không bão hòa về đúng 0 khi mạng rất tự tin
                p = torch.stack([torch.sigmoid(-logits[:, 0]), torch.sigmoid(logits[:, 0])], dim=1).numpy()
            else:
                p = torch.softmax(logits, dim=1).numpy()
            p[np.arange(len(held)), y[held]] = 0.0
            difficulty[repeat, held] = p.sum(axis=1)  # 1 - p(nhãn đúng) = tổng xác suất các lớp khác
    mean = difficulty.mean(axis=0)
    table = pd.DataFrame({"id": ids, "y": y, "difficulty": mean,
                          **{f"repeat_{r}": difficulty[r] for r in range(REPEATS)}})

    stability = np.mean([pearsonr(difficulty[a], difficulty[b])[0]
                         for a in range(REPEATS) for b in range(a + 1, REPEATS)])
    summary = {"oof_accuracy": float((mean < 0.5).mean()), "oof_mean_difficulty": float(mean.mean()),
               "repeat_pearson": float(stability), "n_train": len(y)}
    run_id = f"oracle_score_{DATASET}_s{seed}"
    run_dir = OUT / "scores" / "runs" / run_id
    tracker = ExperimentTracker(
        run_dir, {"run_id": run_id, "experiment": "oracle_order_scoring", "dataset_id": DATASET, "seed": seed,
                  "folds": FOLDS, "repeats": REPEATS, "epochs": base["epochs"], "batch_size": base["batch_size"],
                  "optimizer": base["optimizer"], "split": base["split"],
                  "layers": [dataclasses.asdict(layer) for layer in layers]},
        wandb_mode=base["tracking"]["mode"], wandb_project=base["tracking"]["project"],
        tags=["empirical", "oracle_order", "scoring", DATASET], wandb_name=run_id)
    tracker.log_summary(summary)
    tracker.finish()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return path.name


def variant_config(base: dict, variant: str) -> dict:
    """Config của một biến thể: runs_dir, hậu tố và tag riêng."""
    cfg = copy.deepcopy(base)
    cfg["runs_dir"] = f"{OUT.as_posix()}/{variant}"
    cfg["train_order"]["no_curriculum"] = VARIANTS[variant][1]
    cfg["tracking"]["run_suffix"] = f"oracle_order_{variant}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], variant]
    return cfg


def run_path(base: dict, variant: str, seed: int) -> Path:
    """Thư mục run của một (biến thể, seed)."""
    cfg = variant_config(base, variant)
    return Path(cfg["runs_dir"]) / runner.full_run_id(cfg, DATASET, VARIANTS[variant][0], seed)


def sorted_ids(seed: int, direction: str) -> list[str]:
    """Id mẫu train xếp theo độ khó (`easy`: dễ trước; `hard`: khó trước), hòa thì theo id."""
    table = pd.read_csv(OUT / "scores" / f"seed_{seed}.csv", dtype={"id": str})
    table = table.sort_values(["difficulty", "id"], ascending=[direction == "easy", True])
    return table.id.tolist()


def train_job(job: tuple) -> str:
    """
    Chạy một run trong tiến trình con.

    Tham số:
        job: (config gốc, biến thể, seed).

    Trả về:
        run id.
    """
    base, variant, seed = job
    strategy, _, direction = VARIANTS[variant]
    cfg = variant_config(base, variant)
    extra = {"order_variant": variant, "torch_threads": 1}
    _, data = load_data(base, seed)
    X_train, y_train = data.X_train_scaled, data.y_train
    if direction:
        order = sorted_ids(seed, direction)
        assert sorted(order) == sorted(str(i) for i in data.train_ids), "điểm độ khó không khớp tập train"
        extra["order_hash"] = hashlib.sha256("\n".join(order).encode()).hexdigest()[:16]

        def ordered_batches(**kwargs):
            kwargs["curriculum_result"] = dataclasses.replace(kwargs["curriculum_result"], ordered_train_ids=order)
            return _original_batches(**kwargs)

        runner.create_curriculum_batches = ordered_batches

    last = {}

    def evaluate_with_train(model, X, y, num_classes=None):
        last["train_eval_loss"], metrics = _original_evaluate(model, X_train, y_train, num_classes)
        last["train_eval_accuracy"] = float(metrics["accuracy"])
        return _original_evaluate(model, X, y, num_classes)

    class TrainEvalTracker(_original_tracker):
        def log_epoch(self, record):
            record.update(last)
            super().log_epoch(record)

    loop.evaluate_dataset = evaluate_with_train
    runner.ExperimentTracker = TrainEvalTracker
    try:
        runner.execute_single_run(raw_config=cfg, dataset_id=DATASET, strategy=strategy, seed=seed,
                                  runs_dir=cfg["runs_dir"], resume=True, extra_fields=extra)
    finally:
        runner.create_curriculum_batches = _original_batches
        loop.evaluate_dataset = _original_evaluate
        runner.ExperimentTracker = _original_tracker
    return run_path(base, variant, seed).name


def run_pool(function, jobs: list, workers: int, label: str) -> None:
    """Chạy song song và dừng nếu có job lỗi."""
    print(f"{label}: {len(jobs)} job", flush=True)
    failed, start = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:  # chạy lại script để thử lại
                failed.append(f"{type(exc).__name__}: {exc}")
                print("FAILED", failed[-1], flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f"{label} [{i}/{len(jobs)}] {(time.time() - start) / 60:.1f} min", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} job lỗi ở bước {label}")


def run_all(base: dict, workers: int) -> None:
    """Chấm độ khó rồi huấn luyện mọi biến thể; bỏ qua phần đã xong."""
    for seed in SEEDS:  # sinh split trước để các tiến trình con không cùng ghi một file
        load_data(base, seed)
    run_pool(score_seed, [(base, s) for s in SEEDS if not (OUT / "scores" / f"seed_{s}.csv").is_file()],
             workers, "chấm độ khó")
    run_pool(train_job, [((base, v, s),) for v in VARIANTS for s in SEEDS
                         if not (run_path(base, v, s) / "status.json").is_file()], workers, "huấn luyện")


def load_runs(base: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bảng metric cuối mỗi run, bảng đường cong mỗi epoch)."""
    rows, curves = [], []
    for variant in VARIANTS:
        for seed in SEEDS:
            path = run_path(base, variant, seed)
            if not (path / "status.json").is_file():
                raise FileNotFoundError(f"Chưa xong: {path}")
            metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            rows.append({"variant": variant, "seed": seed, **{m: metrics[m] for m in METRICS}})
            trace = pd.read_json(path / "trace.jsonl", lines=True).drop_duplicates("epoch", keep="last")
            assert len(trace) == base["epochs"], path.name
            keep = ["epoch", "train_loss", "train_eval_loss", "train_eval_accuracy", "val_loss", "val_accuracy"]
            curves.append(trace[keep].assign(variant=variant, seed=seed))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def order_stats(base: dict) -> pd.DataFrame:
    """Chất lượng điểm độ khó và tương quan hạng của nó với thứ tự DDCL, theo seed."""
    rows = []
    for seed in SEEDS:
        _, data = load_data(base, seed)
        table = pd.read_csv(OUT / "scores" / f"seed_{seed}.csv", dtype={"id": str}).set_index("id")
        h = table.loc[[str(i) for i in data.train_ids]].difficulty.to_numpy()
        row = {"seed": seed, "oof_accuracy": float((h < 0.5).mean()),
               "repeat_pearson": float(np.mean([pearsonr(table.repeat_0, table[f"repeat_{r}"])[0]
                                                for r in range(1, REPEATS)]))}
        for strategy in ("ddcl_point", "ddcl_density"):
            result = runner.prepare_curriculum_for_run(
                processed_train_X=data.X_train_scaled, raw_train_X=data.X_train_raw, train_y=data.y_train,
                train_ids=data.train_ids, dataset_id=DATASET, strategy=strategy, seed=seed,
                n_levels=base["bins"]["n_levels"], kde_grid_points=base["bins"]["kde_grid_points"])[0]
            position = {str(sample_id): k for k, sample_id in enumerate(result.ordered_train_ids)}
            row[f"spearman_{strategy}"] = spearmanr([position[str(i)] for i in data.train_ids], h)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(trung bình và nửa KTC 95% theo biến thể; chênh lệch theo cặp seed so với hai mốc No Curriculum)."""
    summary = []
    for variant in VARIANTS:
        part = runs[runs.variant == variant]
        for metric in METRICS:
            x = part[metric].to_numpy()
            half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            summary.append({"variant": variant, "metric": metric, "mean": x.mean(), "std": x.std(ddof=1), "ci": half})
    pairs = []
    for metric in METRICS:
        wide = runs.pivot(index="seed", columns="variant", values=metric)
        for baseline in ("nc_shuffle", "nc_fixed"):
            for variant in VARIANTS:
                if variant == baseline:
                    continue
                stats = paired_stats((wide[variant] - wide[baseline]).to_numpy())
                if metric == "test_loss":  # paired_stats nhân 100; loss giữ đơn vị gốc
                    stats.update({k: stats[k] / 100 for k in ("mean", "ci_low", "ci_high")})
                pairs.append({"metric": metric, "baseline": baseline, "variant": variant, **stats})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = pairs.groupby(["metric", "baseline"]).p.transform(holm)
    return pd.DataFrame(summary), pairs


def plot(curves: pd.DataFrame, runs: pd.DataFrame) -> None:
    """Đường train loss (eval), validation loss, validation accuracy và test accuracy cuối."""
    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mean = curves.groupby(["variant", "epoch"]).mean(numeric_only=True)
    panels = [("train_eval_loss", "Loss trên toàn bộ train (eval, sau epoch)", True),
              ("train_loss", "Loss trung bình các batch trong epoch", True),
              ("val_loss", "Validation loss", False),
              ("val_accuracy", "Validation accuracy", False)]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    for ax, (column, title, log) in zip(axes.flat, panels):
        for variant, (label, color, line) in STYLES.items():
            values = mean.loc[variant][column]
            ax.plot(values.index, values.to_numpy(), color=color, linestyle=line, linewidth=2, label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch")
        if log:
            ax.set_yscale("log")
        ax.grid(color="#e8e8e8")
        ax.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(f"{DATASET}, trung bình 30 seed", fontsize=13)
    figure.savefig(figures / "curves.png", dpi=200)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for position, (variant, (label, color, _)) in enumerate(STYLES.items()):
        x = 100 * runs[runs.variant == variant].test_accuracy.to_numpy()
        jitter = np.random.default_rng(position).uniform(-0.18, 0.18, len(x))
        ax.scatter(x, position + jitter, s=18, color=color, alpha=0.45, linewidths=0)
        half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        ax.errorbar(x.mean(), position, xerr=half, fmt="D", color="#191919", markersize=7, capsize=4)
        ax.annotate(f"{x.mean():.1f}", (x.mean(), position - 0.3), ha="center", fontsize=10)
    ax.set_yticks(range(len(STYLES)), [s[0] for s in STYLES.values()])
    ax.set_ylim(len(STYLES) - 0.5, -0.7)
    ax.set_xlabel("Test accuracy (%): từng seed, trung bình và KTC 95%")
    ax.grid(axis="x", color="#e8e8e8")
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(figures / "test_accuracy.png", dpi=200)
    plt.close(figure)


def report(base: dict) -> None:
    """Ghi CSV, vẽ hình và in tóm tắt."""
    runs, curves = load_runs(base)
    summary, pairs = summarise(runs)
    stats = order_stats(base)
    mean_curves = curves.groupby(["variant", "epoch"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    for name, frame in (("runs", runs), ("summary", summary), ("paired", pairs), ("curves", mean_curves),
                        ("order_stats", stats)):
        frame.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    plot(curves, runs)

    pd.set_option("display.width", 200)
    print("\nĐiểm độ khó (trung bình 30 seed)")
    print(stats.drop(columns="seed").mean().round(3).to_string())
    print("\nTrung bình test theo biến thể")
    print(summary.pivot(index="variant", columns="metric", values="mean").loc[list(VARIANTS), METRICS].round(4).to_string())
    print("\nChênh lệch theo cặp seed (điểm %; test_loss theo đơn vị gốc)")
    print(pairs[pairs.metric.isin(["test_accuracy", "test_balanced_accuracy", "test_loss"])].round(4).to_string(index=False))
    for column in ("train_eval_loss", "train_loss", "val_loss", "val_accuracy"):
        table = mean_curves.pivot(index="variant", columns="epoch", values=column)
        print(f"\n{column} theo epoch")
        print(table.loc[list(VARIANTS), [1, 2, 5, 10, 20, 50, 100, 200]].round(4).to_string())


def main() -> None:
    """Điểm vào."""
    parser = argparse.ArgumentParser(description="Thứ tự học theo độ khó đo bằng mạng No Curriculum")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-only", action="store_true", help="Chỉ tổng hợp kết quả đã có")
    args = parser.parse_args()
    base = runner.load_yaml_or_json_config(CONFIG_PATH)
    if not args.report_only:
        run_all(base, args.workers)
    report(base)


if __name__ == "__main__":
    main()
