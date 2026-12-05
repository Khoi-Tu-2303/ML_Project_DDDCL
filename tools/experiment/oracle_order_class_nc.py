"""
Bổ sung No Curriculum xếp liền theo lớp (`train_order.no_curriculum: author`, thứ tự cố định mọi epoch)
cho thí nghiệm `oracle_order_run.py`, cùng thiết lập, 30 seed, rồi vẽ train loss và validation accuracy cạnh
DDCL Point, DDCL Density và thứ tự theo độ khó từ mạng.

Biến thể `nc_class` chỉ được đăng ký trong script này, nên các bảng của sáu biến thể gốc không đổi.
Chạy từ thư mục gốc (chạy lại sẽ bỏ qua run đã xong):

    .\\.venv\\Scripts\\python.exe tools/experiment/oracle_order_class_nc.py --workers 8

Kết quả: run trong `outputs/oracle_order/nc_class/`, `class_nc_paired.csv`,
`figures/loss_accuracy_class_nc.png`,
`figures/loss_accuracy_zoom.png`.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plot"))
import oracle_order_run as experiment  # noqa: E402
import plot_oracle_loss as plots  # noqa: E402
from noise_liver30 import paired_stats  # noqa: E402

# đăng ký ở cấp module để tiến trình con (spawn) cũng thấy biến thể này
experiment.VARIANTS["nc_class"] = ("no_curriculum", "author", None)
LINES = {"nc_class": ("No Curriculum", "#191919", "--"),
         **{k: v for k, v in plots.POSTER.items() if k != "nc_fixed"}}


def main() -> None:
    """Chạy các run còn thiếu, so sánh theo cặp seed với nc_class và vẽ hình."""
    parser = argparse.ArgumentParser(description="No Curriculum xếp theo lớp cho thí nghiệm thứ tự học")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    base = experiment.runner.load_yaml_or_json_config(experiment.CONFIG_PATH)
    jobs = [((base, "nc_class", s),) for s in experiment.SEEDS
            if not (experiment.run_path(base, "nc_class", s) / "status.json").is_file()]
    if jobs:
        experiment.run_pool(experiment.train_job, jobs, args.workers, "nc_class")

    runs, curves = experiment.load_runs(base)
    pairs = []
    for metric in ("test_accuracy", "test_balanced_accuracy"):
        wide = runs.pivot(index="seed", columns="variant", values=metric)
        for variant in LINES:
            if variant != "nc_class":
                pairs.append({"metric": metric, "variant": variant, "baseline": "nc_class",
                              **paired_stats((wide[variant] - wide.nc_class).to_numpy())})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(experiment.OUT / "class_nc_paired.csv", index=False, lineterminator="\n")

    plots.POSTER = LINES
    plots.FIGURE_LOSS_ACCURACY = experiment.OUT / "figures" / "loss_accuracy_class_nc.png"
    plots.draw_loss_accuracy(curves)
    plots.draw_zoom(curves, experiment.OUT / "figures" / "loss_accuracy_zoom.png")
    median = curves.groupby(["variant", "epoch"]).train_eval_loss.median().unstack()
    print("\nTrain loss (trung vị)")
    print(median.loc[list(LINES), [1, 5, 10, 20, 50, 100, 200]].to_string(float_format="%.2g"))
    print("\nTest (%), trung bình")
    print((100 * runs[runs.variant.isin(LINES)].groupby("variant")[["test_accuracy", "test_balanced_accuracy"]]
           .mean()).round(2).to_string())
    print("\nChênh lệch theo cặp so với nc_class (điểm %)")
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
