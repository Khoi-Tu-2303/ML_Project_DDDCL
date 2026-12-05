"""Tổng hợp kết quả outputs/uci_small/runs thành bảng chỉ số, CSV và biểu đồ loss.

Sinh ra trong outputs/uci_small/report/:
  per_run.csv, report.md, loss_<dataset>.png (train + validation), loss_val_all.png

Usage (chạy từ gốc repo):
  python tools/experiment/uci_small_report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path("outputs/uci_small")
OUT = ROOT / "report"
SEEDS = [0]  # khớp `seeds` trong configs/uci_small_*.yaml
DATASETS = ["hepatitis", "appendicitis", "glass", "sonar", "bupa", "ecoli", "ionosphere", "haberman"]
# thứ tự cố định; màu đã kiểm tra mù màu, kiểu nét là mã hóa phụ
STRATEGIES = {
    "no_curriculum": ("No curriculum", "#257de0", "-"),
    "ddcl_density": ("DDCL Density", "#f47230", "--"),
    "ddcl_point": ("DDCL Point", "#00b894", "-."),
}
METRICS = {
    "test_accuracy": "Accuracy (%)", "test_macro_f1": "Macro-F1 (%)",
    "test_balanced_accuracy": "Balanced acc. (%)", "test_loss": "Test loss",
    "train_loss": "Train loss cuối", "val_loss": "Val loss cuối", "val_loss_min": "Val loss thấp nhất",
    "val_loss_min_epoch": "Epoch đạt thấp nhất", "val_accuracy": "Val acc. cuối (%)",
}
PERCENT = {"test_accuracy", "test_macro_f1", "test_balanced_accuracy", "val_accuracy"}


def load_runs() -> tuple[pd.DataFrame, dict]:
    """Return (one row per run, {(dataset, strategy): {"train_loss"|"val_loss": array (seeds, epochs)}})."""
    rows, curves = [], {}
    for dataset in DATASETS:
        for strategy in STRATEGIES:
            train, val = [], []
            for seed in SEEDS:
                run = ROOT / "runs" / f"{dataset}_{strategy}_s{seed}_uci"
                if not (run / "status.json").is_file():
                    raise SystemExit(f"Missing run: {run.name}")
                metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                trace = {}
                for line in (run / "trace.jsonl").read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    trace[record["epoch"]] = record  # bản ghi cuối thắng nếu run từng bị chạy lại
                records = [trace[e] for e in sorted(trace)]
                train.append([r["train_loss"] for r in records])
                val.append([r["val_loss"] for r in records])
                preds = pd.read_csv(run / "predictions.csv")
                rows.append({
                    "dataset": dataset, "strategy": strategy, "seed": seed,
                    **{k: metrics[k] for k in ("test_accuracy", "test_macro_f1", "test_balanced_accuracy", "test_loss")},
                    "test_macro_f1_present": f1_score(
                        preds.y_true, preds.y_pred, labels=sorted(preds.y_true.unique()), average="macro", zero_division=0.0
                    ),
                    "train_loss": train[-1][-1], "val_loss": val[-1][-1], "val_loss_min": min(val[-1]),
                    "val_loss_min_epoch": int(np.argmin(val[-1])) + 1,
                    "val_accuracy": metrics["last_epoch_val_accuracy"],
                })
            curves[dataset, strategy] = {"train_loss": np.array(train), "val_loss": np.array(val)}
    return pd.DataFrame(rows), curves


def style(ax, title: str) -> None:
    """Recessive grid and axes, shared by every panel."""
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(ax, curves: dict, dataset: str, key: str) -> None:
    """Loss per epoch of the three strategies (mean over SEEDS, i.e. the raw curve with one seed)."""
    for strategy, (label, color, line) in STRATEGIES.items():
        mean = curves[dataset, strategy][key].mean(axis=0)
        ax.plot(np.arange(1, len(mean) + 1), mean, color=color, linestyle=line, linewidth=1.8, label=label)


def plot(curves: dict) -> None:
    """One figure per dataset (train and validation loss) and one overview of validation loss."""
    for dataset in DATASETS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key, title in zip(axes, ("train_loss", "val_loss"), ("Train loss", "Validation loss")):
            draw(ax, curves, dataset, key)
            style(ax, title)
        axes[0].set_ylabel("Loss (seed 0)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
        fig.suptitle(dataset, x=0.01, ha="left", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(OUT / f"loss_{dataset}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, dataset in zip(axes.flat, DATASETS):
        draw(ax, curves, dataset, "val_loss")
        style(ax, dataset)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Validation loss (seed 0)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "loss_val_all.png", dpi=150)
    plt.close(fig)


def cell(value: float, metric: str) -> str:
    """One value in the unit of the report."""
    if metric in PERCENT:
        return f"{100 * value:.2f}"
    return f"{value:.0f}" if metric == "val_loss_min_epoch" else f"{value:.3f}"


def write_report(runs: pd.DataFrame) -> None:
    """Write report.md: one table per dataset and an overview of accuracy / macro-F1."""
    names = " | ".join(v[0] for v in STRATEGIES.values())
    rule = "|---|" + "---|" * len(STRATEGIES)
    table = runs.set_index(["dataset", "strategy"])
    lines = ["# No curriculum, DDCL Density, DDCL Point trên 8 dataset nhỏ", "",
             "MLP 64-32, 200 epoch, **một seed (0)**, chia 70/20/10 phân tầng. SMOTE tắt cho No curriculum, bật cho hai DDCL.", ""]
    for metric in ("test_accuracy", "test_macro_f1"):
        lines += [f"## Tổng quan: test {METRICS[metric]}", "", f"| Dataset | {names} |", rule]
        for dataset in DATASETS:
            lines.append(f"| {dataset} | " + " | ".join(cell(table.loc[(dataset, s), metric], metric) for s in STRATEGIES) + " |")
        lines.append("| **Trung bình** | " + " | ".join(cell(runs[runs.strategy == s][metric].mean(), metric) for s in STRATEGIES) + " |")
        lines.append("")
    for dataset in DATASETS:
        lines += [f"## {dataset}", "", f"| Chỉ số | {names} |", rule]
        for metric, label in METRICS.items():
            lines.append(f"| {label} | " + " | ".join(cell(table.loc[(dataset, s), metric], metric) for s in STRATEGIES) + " |")
        lines += ["", f"![loss {dataset}](loss_{dataset}.png)", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    """Load all runs, write tables and figures, and print the headline table."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs, curves = load_runs()
    runs.to_csv(OUT / "per_run.csv", index=False)
    plot(curves)
    write_report(runs)
    print((OUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
