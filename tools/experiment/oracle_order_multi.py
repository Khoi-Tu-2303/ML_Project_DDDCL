"""
Thí nghiệm `oracle_order_run.py` (thứ tự học theo độ khó đo bằng mạng No Curriculum ngoài mẫu) trên
banknote, breast_cancer_diagnostic, cancer và new_thyroid, thêm biến thể No Curriculum xếp liền theo lớp
(`nc_class`). Quy trình, số seed và thiết lập giữ như clean1; mọi run ghi W&B offline, tags `empirical`,
`oracle_order`.

Mỗi dataset có thư mục `outputs/oo/<mã>/` (bn, bcd, cc, nt): scores/, <mã biến thể>/ (run), các CSV và
figures/. Chạy từ thư mục gốc (chạy lại sẽ bỏ qua phần đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_multi.py --workers 8
    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_multi.py --variants oracle_easy
    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_multi.py --variants nc_class ddcl_point ddcl_density oracle_easy
    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_multi.py --report-only --variants nc_class ddcl_point ddcl_density oracle_easy
"""

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plot"))
import oracle_order_run as experiment  # noqa: E402
import plot_oracle_loss as plots  # noqa: E402
from noise_liver30 import paired_stats  # noqa: E402

CONFIG_PATH = "configs/empirical/empirical_oracle_order_multi.yaml"
ALIAS = {"banknote": "bn", "breast_cancer_diagnostic": "bcd", "cancer": "cc", "new_thyroid": "nt"}
CODE = {"nc_shuffle": "shuf", "nc_fixed": "fix", "nc_class": "cls", "oracle_easy": "easy", "oracle_hard": "hard",
        "ddcl_point": "pt", "ddcl_density": "den"}

# đăng ký ở cấp module để tiến trình con (spawn) cũng thấy
experiment.VARIANTS["nc_class"] = ("no_curriculum", "author", None)
experiment.STYLES["nc_class"] = ("No Curriculum (xếp theo lớp)", "#ec4647", ":")
LINES = {"nc_class": ("No Curriculum", "#191919", "--"),
         **{k: v for k, v in plots.POSTER.items() if k != "nc_fixed"}}


def variant_config(base: dict, variant: str) -> dict:
    """Config của một biến thể: runs_dir, hậu tố ngắn và tag riêng."""
    cfg = copy.deepcopy(base)
    cfg["runs_dir"] = f"{experiment.OUT.as_posix()}/{CODE[variant]}"
    cfg["train_order"]["no_curriculum"] = experiment.VARIANTS[variant][1]
    cfg["tracking"]["run_suffix"] = f"oo_{CODE[variant]}"
    cfg["tracking"]["tags"] = [*base["tracking"]["tags"], variant]
    return cfg


def select(dataset: str) -> None:
    """Trỏ module thí nghiệm sang một dataset (gọi trong tiến trình chính và trong mỗi job)."""
    experiment.DATASET = dataset
    experiment.OUT = Path("outputs/oo") / ALIAS[dataset]
    experiment.variant_config = variant_config


def score_job(dataset: str, base: dict, seed: int) -> str:
    """Chấm độ khó một seed của một dataset."""
    select(dataset)
    return experiment.score_seed(base, seed)


def run_job(dataset: str, base: dict, variant: str, seed: int) -> str:
    """Huấn luyện một (dataset, biến thể, seed)."""
    select(dataset)
    return experiment.train_job((base, variant, seed))


def run_dataset(dataset: str, base: dict, workers: int, variants: list[str]) -> None:
    """Chấm độ khó rồi huấn luyện các biến thể `variants` của một dataset; bỏ qua phần đã xong."""
    select(dataset)
    for seed in experiment.SEEDS:  # sinh split trước để các tiến trình con không cùng ghi một file
        experiment.load_data(base, seed)
    experiment.run_pool(score_job, [(dataset, base, s) for s in experiment.SEEDS
                                    if not (experiment.OUT / "scores" / f"seed_{s}.csv").is_file()],
                        workers, f"{dataset}: chấm độ khó")
    experiment.run_pool(run_job, [(dataset, base, v, s) for v in variants for s in experiment.SEEDS
                                  if not (experiment.run_path(base, v, s) / "status.json").is_file()],
                        workers, f"{dataset}: huấn luyện")


def report(dataset: str, base: dict) -> None:
    """CSV, hình và bảng in của một dataset, kèm hình 200 epoch có ô phóng to."""
    select(dataset)
    print(f"\n################ {dataset} ################")
    experiment.report(base)
    _, curves = experiment.load_runs(base)
    plots.POSTER = LINES
    plots.draw_zoom(curves, experiment.OUT / "figures" / "loss_accuracy_zoom.png", title=f"{dataset}, 30 seed")


def report_four(dataset: str, base: dict) -> None:
    """
    Tổng hợp bốn đường của hình clean1 (nc_class, DDCL Point, DDCL Density, độ khó từ mạng) cho một dataset.

    Tham số:
        dataset: id dataset.
        base: config gốc.

    Ghi `four_runs.csv`, `four_paired.csv` (độ khó từ mạng trừ ba đường kia, theo cặp seed) và
    `figures/loss_accuracy_zoom.png`.
    """
    select(dataset)
    every = dict(experiment.VARIANTS)
    experiment.VARIANTS.clear()
    experiment.VARIANTS.update({v: every[v] for v in LINES})
    try:
        runs, curves = experiment.load_runs(base)
    finally:
        experiment.VARIANTS.clear()
        experiment.VARIANTS.update(every)
    pairs = []
    for metric in ("test_accuracy", "test_balanced_accuracy"):
        wide = runs.pivot(index="seed", columns="variant", values=metric)
        for other in LINES:
            if other != "oracle_easy":
                pairs.append({"metric": metric, "variant": "oracle_easy", "baseline": other,
                              **paired_stats((wide.oracle_easy - wide[other]).to_numpy())})
    pairs = pd.DataFrame(pairs)
    runs.to_csv(experiment.OUT / "four_runs.csv", index=False, lineterminator="\n")
    pairs.to_csv(experiment.OUT / "four_paired.csv", index=False, lineterminator="\n")
    (experiment.OUT / "figures").mkdir(parents=True, exist_ok=True)
    plots.POSTER = LINES
    plots.draw_zoom(curves, experiment.OUT / "figures" / "loss_accuracy_zoom.png", title=f"{dataset}, 30 seed")

    print(f"\n################ {dataset} ################")
    print((100 * runs.groupby("variant")[["test_accuracy", "test_balanced_accuracy"]].mean()).loc[list(LINES)]
          .round(2).to_string())
    print(pairs.round(4).to_string(index=False))
    mean = curves.groupby(["variant", "epoch"]).train_eval_loss.mean()
    print("Train loss trung bình")
    print(mean.unstack().loc[list(LINES), [1, 5, 10, 20, 50, 200]].to_string(float_format="%.2g"))
    print("Train loss trung bình epoch 150-200")
    print(mean[mean.index.get_level_values("epoch") >= 150].groupby("variant").mean().loc[list(LINES)]
          .to_string(float_format="%.2g"))
    accuracy = 100 * curves.groupby(["variant", "epoch"]).val_accuracy.mean()
    print("Validation accuracy (%)")
    print(accuracy.unstack().loc[list(LINES), [1, 5, 10, 20, 50, 200]].to_string(float_format="%.1f"))


def main() -> None:
    """Điểm vào."""
    parser = argparse.ArgumentParser(description="Thứ tự học theo độ khó từ mạng trên bốn dataset")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--datasets", nargs="+", default=list(ALIAS), choices=list(ALIAS))
    parser.add_argument("--variants", nargs="+", default=list(CODE), choices=list(CODE),
                        help="Chỉ huấn luyện các biến thể này; đủ bốn đường của hình clean1 thì tổng hợp bốn đường")
    parser.add_argument("--report-only", action="store_true", help="Chỉ tổng hợp kết quả đã có")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = experiment.runner.load_yaml_or_json_config(CONFIG_PATH)
    for dataset in args.datasets:
        if not args.report_only:
            run_dataset(dataset, base, args.workers, args.variants)
        if set(args.variants) == set(CODE):
            report(dataset, base)
        elif set(args.variants) >= set(LINES) or args.report_only:
            report_four(dataset, base)


if __name__ == "__main__":
    main()
