"""Tổng hợp thí nghiệm loss_gap_run.py: hình, bảng so sánh ghép cặp theo seed và thống kê batch.

Usage (chạy từ gốc repo, sau khi loss_gap_run.py chạy xong):
  python tools/experiment/loss_gap_report.py
Đầu ra (outputs/loss_gap/report/):
  train_eval_<strategy>.png  loss eval() trên train thật theo epoch, thang log, trung bình theo seed
  comparison.csv             mỗi biến thể so với control: chênh lệch ghép cặp, số seed cao hơn, Wilcoxon, Holm
  versus_nosmote.csv         smote / strat / batchshuffle so với nosmote (đổi đúng một yếu tố)
  batch_stats.csv            tỉ lệ batch chỉ có một lớp và độ lệch phân bố lớp của batch
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from dddcl import runner
from dddcl.data.hf import load_dataset_from_release
from dddcl.data.preprocess import prepare_processed_split
from dddcl.data.splits import get_or_create_split, resolve_split_spec
from dddcl.training.loop import create_curriculum_batches
from loss_gap_run import DATASETS, DDCL, OUT_ROOT, VARIANTS, stratified_order, variant_config

EPOCHS = (10, 50, 100, 200)
STYLES = {"control": ("No Curriculum", "#0b0b0b", "-"), "smote": ("DDCL + SMOTE", "#eda100", "-"),
          "nosmote": ("DDCL, không SMOTE", "#2a78d6", "-"), "strat": ("DDCL, batch đúng tỉ lệ lớp", "#1baf7a", "--"),
          "batchshuffle": ("DDCL, xáo thứ tự batch", "#c2417a", "-.")}


def load_runs(root: Path) -> tuple[pd.DataFrame, dict]:
    """Đọc mọi run đã xong.

    Trả về:
        (bảng dài dataset, variant, strategy, seed, epoch, metric, value;
         {(dataset, variant, strategy): mảng (n_seed, n_epoch) của train eval loss}).
    """
    rows, curves = [], {}
    for variant in VARIANTS:
        for path in sorted((root / variant).iterdir()):
            if not ((path / "status.json").is_file() and (path / "train_eval.jsonl").is_file()):
                continue
            config = json.loads((path / "resolved_config.json").read_text(encoding="utf-8"))
            trace = [json.loads(x) for x in (path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            evals = [json.loads(x) for x in (path / "train_eval.jsonl").read_text(encoding="utf-8").splitlines()]
            final = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            key = (config["dataset_id"], variant, config["strategy"])
            curves.setdefault(key, {})[config["seed"]] = [r["train_eval_loss"] for r in evals]
            base = dict(dataset=key[0], variant=variant, strategy=key[2], seed=config["seed"])
            for epoch in EPOCHS:
                if epoch > len(trace):
                    continue
                values = {"train_eval_loss": evals[epoch - 1]["train_eval_loss"],
                          "train_loss_log": trace[epoch - 1]["train_loss"],
                          "val_loss": trace[epoch - 1]["val_loss"]}
                if epoch == len(trace):  # test chỉ được đánh giá sau epoch cuối
                    values.update(test_loss=final["test_loss"], test_macro_f1=final["test_macro_f1"])
                rows += [dict(base, epoch=epoch, metric=m, value=v) for m, v in values.items()]
    stacked = {k: np.array([v[s] for s in sorted(v)]) for k, v in curves.items()}
    return pd.DataFrame(rows), stacked


def holm(p_values: pd.Series) -> pd.Series:
    """Hiệu chỉnh Holm cho một họ p-value."""
    order = p_values.sort_values().index
    m, running, out = len(p_values), 0.0, {}
    for i, index in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[index]))
        out[index] = running
    return pd.Series(out)[p_values.index]


def compare(data: pd.DataFrame, reference: str, variants: list[str]) -> pd.DataFrame:
    """So từng (dataset, strategy, variant, metric, epoch) với biến thể tham chiếu, ghép cặp theo seed.

    `reference="control"` so với No Curriculum; tham chiếu khác thì so cùng strategy.
    Họ hiệu chỉnh Holm là mọi phép so của cùng một (metric, epoch).
    """
    out = []
    keys = ["dataset", "strategy", "variant", "metric", "epoch"]
    for (dataset, strategy, variant, metric, epoch), group in data[data.variant.isin(variants)].groupby(keys):
        ref = data[(data.dataset == dataset) & (data.variant == reference) & (data.metric == metric)
                   & (data.epoch == epoch)]
        if reference != "control":
            ref = ref[ref.strategy == strategy]
        pair = group.set_index("seed").value.to_frame("v").join(ref.set_index("seed").value.rename("r"), how="inner")
        diff = pair.v - pair.r
        p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)
        out.append(dict(dataset=dataset, strategy=strategy, variant=variant, metric=metric, epoch=epoch,
                        n=len(pair), mean=pair.v.mean(), reference_mean=pair.r.mean(), mean_diff=diff.mean(),
                        median_diff=diff.median(), n_higher=int((diff > 0).sum()), n_lower=int((diff < 0).sum()), p=p))
    table = pd.DataFrame(out)
    table["p_holm"] = table.groupby(["metric", "epoch"], group_keys=False).p.apply(holm)
    return table


def plot_curves(curves: dict, out: Path) -> None:
    """Mỗi strategy một hình 2x2: train eval loss trung bình của control và các biến thể."""
    for strategy in DDCL:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
        for ax, dataset in zip(axes.flat, DATASETS):
            for variant, (name, color, style) in STYLES.items():
                key = (dataset, variant, "no_curriculum" if variant == "control" else strategy)
                if key not in curves:
                    continue
                mean = curves[key].mean(axis=0)
                ax.plot(np.arange(1, len(mean) + 1), mean, color=color, ls=style, lw=1.5, label=name)
            ax.set_yscale("log")
            ax.set_title(dataset, fontsize=11)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss eval() trên train thật")
            ax.grid(color="#e5e5e2", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{strategy}: loss eval() trên train thật, trung bình theo seed (thang log)")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.96))
        fig.savefig(out / f"train_eval_{strategy}.png", dpi=140)
        plt.close(fig)


def batch_stats(seeds: list[int]) -> pd.DataFrame:
    """Dựng lại batch của từng biến thể và đo độ lệch lớp.

    batchshuffle có cùng thành phần batch với nosmote nên không tính riêng.

    Trả về:
        Bảng trung bình theo seed: pure_batches (tỉ lệ batch một lớp), class_skew (khoảng cách total variation
        trung bình giữa phân bố lớp của batch và của toàn tập train), n_synthetic.
    """
    rows = []
    for dataset in DATASETS:
        bundle = load_dataset_from_release(Path("hf_release"), dataset)
        for variant in ("control", "smote", "nosmote", "strat"):
            config = variant_config(variant)
            for seed in seeds:
                split = get_or_create_split(bundle, seed, resolve_split_spec(config.get("split")), Path("outputs/splits"))
                p = prepare_processed_split(bundle, split)
                for strategy in config["strategies"]:
                    s = runner.resolve_run_settings(config, dataset, strategy)
                    result, X, y, ids = runner.prepare_curriculum_for_run(
                        p.X_train_scaled, p.X_train_raw, p.y_train, p.train_ids, dataset, strategy, seed,
                        n_levels=s["n_levels"], train_order=s["order_source"], train_file_pos=p.train_file_pos,
                        kde_grid_points=s["kde_grid_points"], smote_settings=s["smote_settings"],
                        scale=p.scaler.transform)
                    if variant == "strat":
                        label_of = {sid: int(c) for sid, c in zip(ids, y)}
                        order = stratified_order(result.ordered_train_ids, label_of)
                        result = dataclasses.replace(result, ordered_train_ids=order)
                    batches = create_curriculum_batches(X, y, ids, result, s["batch_size"])
                    prior = np.bincount(y, minlength=bundle.n_classes) / len(y)
                    skew = [0.5 * np.abs(np.bincount(b.y.numpy(), minlength=bundle.n_classes) / len(b.y) - prior).sum()
                            for b in batches]
                    rows.append(dict(dataset=dataset, variant=variant, strategy=strategy,
                                     pure_batches=np.mean([len(np.unique(b.y.numpy())) == 1 for b in batches]),
                                     class_skew=np.mean(skew), n_synthetic=len(y) - len(p.y_train)))
    return pd.DataFrame(rows).groupby(["dataset", "strategy", "variant"], as_index=False).mean()


def main() -> None:
    """Đọc run, ghi hình và bảng, in tóm tắt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    out = args.root / "report"
    out.mkdir(parents=True, exist_ok=True)

    data, curves = load_runs(args.root)
    counts = {k: len(v) for k, v in curves.items()}
    print("số run mỗi ô:", sorted(set(counts.values())), "số ô:", len(counts))
    plot_curves(curves, out)
    versus_control = compare(data, "control", ["smote", "nosmote", "strat", "batchshuffle"])
    versus_control.to_csv(out / "comparison.csv", index=False)
    versus_nosmote = compare(data, "nosmote", ["smote", "strat", "batchshuffle"])
    versus_nosmote.to_csv(out / "versus_nosmote.csv", index=False)
    stats = batch_stats(sorted(data.seed.unique().tolist()))
    stats.to_csv(out / "batch_stats.csv", index=False)

    pd.set_option("display.width", 200)
    last = int(data.epoch.max())
    for name, table in [("so với control", versus_control), ("so với nosmote", versus_nosmote)]:
        for metric in ["train_eval_loss", "val_loss", "test_loss", "test_macro_f1"]:
            t = table[(table.metric == metric) & (table.epoch == last)]
            print(f"\n== {metric} epoch {last}, {name}")
            print(t[["dataset", "strategy", "variant", "mean", "reference_mean", "mean_diff", "n_higher", "n_lower",
                     "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for epoch in EPOCHS[:-1]:
        t = versus_control[(versus_control.metric == "train_eval_loss") & (versus_control.epoch == epoch)]
        print(f"\n== train_eval_loss epoch {epoch}, so với control")
        print(t[["dataset", "strategy", "variant", "mean", "reference_mean", "n_higher", "p_holm"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\n== batch")
    print(stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
