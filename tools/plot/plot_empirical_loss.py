"""Vẽ đường loss (train và validation) của No Curriculum, DDCL-Density, DDCL-Point cho từng dataset.

Đọc trace.jsonl của các run đã xong trong outputs/empirical_different_strategies (chỉ đọc), lấy trung bình
theo seed, dải mờ là ±1 độ lệch chuẩn. Ảnh được ghi vào outputs/empirical_loss_figures/.

Usage (chạy từ gốc repo):
  python tools/plot/plot_empirical_loss.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("outputs/empirical_different_strategies")
OUT = Path("outputs/empirical_loss_figures")
STRATEGIES = {
    "no_curriculum": ("No Curriculum", "#2a78d6", "-"),
    "ddcl_density": ("DDCL-Density", "#1baf7a", "--"),
    "ddcl_point": ("DDCL-Point", "#eda100", "-."),
}
METRICS = {"train_loss": "Train loss", "val_loss": "Validation loss"}


def load_curves(seed: int | None = None) -> dict:
    """Return {dataset: {strategy: {metric: array (n_seeds, n_epochs)}}} for the completed runs.

    `seed` keeps only the runs of that seed (None = every seed).
    """
    runs: dict = {}
    for path in sorted(RUNS.iterdir()):
        if not (path / "status.json").is_file():
            continue
        if json.loads((path / "status.json").read_text(encoding="utf-8")).get("status") != "completed":
            continue
        config = json.loads((path / "resolved_config.json").read_text(encoding="utf-8"))
        if config["strategy"] not in STRATEGIES or (seed is not None and config["seed"] != seed):
            continue
        rows = [json.loads(line) for line in (path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["epoch"] for r in rows] == list(range(1, len(rows) + 1)), f"broken trace: {path.name}"
        by_metric = runs.setdefault(config["dataset_id"], {}).setdefault(config["strategy"], {m: [] for m in METRICS})
        for metric in METRICS:
            by_metric[metric].append([r[metric] for r in rows])
    return {d: {s: {m: np.array(v) for m, v in c.items()} for s, c in per.items()} for d, per in runs.items()}


def draw(ax, per_strategy: dict, metric: str) -> None:
    """Draw mean ± std over seeds of `metric` for every available strategy on `ax`."""
    for strategy, (name, color, style) in STRATEGIES.items():
        if strategy not in per_strategy:
            continue
        values = per_strategy[strategy][metric]
        epochs = np.arange(1, values.shape[1] + 1)
        mean = values.mean(axis=0)
        if len(values) > 1:  # một seed thì không có dải std
            std = values.std(axis=0, ddof=1)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.12, lw=0)
        ax.plot(epochs, mean, color=color, ls=style, lw=1.8, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(METRICS[metric])
    ax.grid(color="#e5e5e2", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    """Write one figure per dataset and one overview per metric; print the final-epoch means."""
    curves = load_curves()
    OUT.mkdir(parents=True, exist_ok=True)
    complete = [d for d in sorted(curves) if set(curves[d]) == set(STRATEGIES)]

    for dataset in complete:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, metric in zip(axes, METRICS):
            draw(ax, curves[dataset], metric)
        seeds = {len(c["train_loss"]) for c in curves[dataset].values()}
        fig.suptitle(f"{dataset}: trung bình {'/'.join(map(str, sorted(seeds)))} seed, dải ±1 std")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        fig.savefig(OUT / f"{dataset}.png", dpi=150)
        plt.close(fig)

    for metric, title in METRICS.items():
        n_rows = (len(complete) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(11, 3.8 * n_rows), squeeze=False)
        for ax, dataset in zip(axes.flat, complete):
            draw(ax, curves[dataset], metric)
            ax.set_title(dataset, fontsize=11)
        for ax in axes.flat[len(complete):]:
            ax.set_visible(False)
        fig.suptitle(f"{title}: trung bình theo seed, dải ±1 std")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(OUT / f"overview_{metric}.png", dpi=150)
        plt.close(fig)

    for dataset in sorted(curves):
        for strategy, c in curves[dataset].items():
            print(f"{dataset:26s} {strategy:14s} n={len(c['train_loss'])} "
                  + " ".join(f"{m}={c[m][:, -1].mean():.4f}±{c[m][:, -1].std(ddof=1):.4f}" for m in METRICS))
    print("complete:", complete)
    print("incomplete:", {d: sorted(curves[d]) for d in sorted(curves) if d not in complete})


if __name__ == "__main__":
    main()
