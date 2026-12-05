"""Sáu chiến lược trong outputs/empirical_different_strategies có mắc lỗi khác nhau không?

So dự đoán test theo từng seed trên 4 dataset có đủ 6 chiến lược (chỉ đọc kết quả đã lưu). Mốc đối chứng: train
thêm No Curriculum với cùng split và thứ tự, chỉ đổi seed khởi tạo trọng số (ghi vào outputs/error_diversity_control,
tắt tracking). Khác biệt giữa hai chiến lược chỉ đáng kể khi lớn hơn khác biệt do đổi khởi tạo.

  disagree  % mẫu test hai mô hình dự đoán khác nhau
  jaccard   số lỗi chung / số mẫu có ít nhất một bên sai (gộp qua 30 seed)

Chạy từ thư mục gốc: python tools/analysis/strategy_error_diversity.py
"""

import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from dddcl.runner import execute_single_run, load_yaml_or_json_config

RUNS = Path("outputs/empirical_different_strategies")
CONTROL = Path("outputs/error_diversity_control")
OUT = Path("outputs/error_diversity")
DATASETS = ["banknote", "breast_cancer_diagnostic", "haberman", "new_thyroid"]
STRATEGIES = {"no_curriculum": "NoCL", "ddcl_density": "Density", "ddcl_point": "Point", "self_paced": "SP",
              "sp_ddcl_density": "SP-Density", "sp_ddcl_point": "SP-Point"}
REINIT = "NoCL khởi tạo khác"
SEEDS = range(30)


def train_control(job: tuple[str, int]) -> None:
    """Train No Curriculum của (dataset, seed) với khởi tạo khác; kiểm tra thiết lập trùng run gốc."""
    dataset, seed = job
    torch.set_num_threads(1)
    cfg = copy.deepcopy(load_yaml_or_json_config("configs/empirical/single_model_empirical_base.yaml"))
    cfg.update(runs_dir=str(CONTROL), datasets=[dataset], strategies=["no_curriculum"], seeds=[seed])
    cfg["tracking"] = {"mode": "disabled", "run_suffix": "reinit"}
    result = execute_single_run(cfg, dataset, "no_curriculum", seed, runs_dir=CONTROL, init_seed=1000 + seed,
                                extra_fields={"init_seed": 1000 + seed})
    new = json.loads((CONTROL / result["run_id"] / "resolved_config.json").read_text(encoding="utf-8"))
    old = json.loads((RUNS / f"{dataset}_no_curriculum_s{seed}_diff_stra" / "resolved_config.json")
                     .read_text(encoding="utf-8"))
    differing = {k for k in set(new) | set(old) if new.get(k) != old.get(k)} - {"run_id", "init_seed"}
    assert not differing, f"{result['run_id']}: thiết lập lệch run gốc ở {differing}"


def load(dataset: str, seed: int) -> pd.DataFrame:
    """Bảng (row_id) x (y_true, dự đoán của từng chiến lược và của đối chứng)."""
    paths = {label: RUNS / f"{dataset}_{s}_s{seed}_diff_stra" for s, label in STRATEGIES.items()}
    paths[REINIT] = CONTROL / f"{dataset}_no_curriculum_s{seed}_reinit"
    table = None
    for label, path in paths.items():
        p = pd.read_csv(path / "predictions.csv").set_index("row_id")
        if table is None:
            table = p[["y_true"]].copy()
        assert set(p.index) == set(table.index) and (p.y_true.loc[table.index] == table.y_true).all(), path.name
        table[label] = p.y_pred.loc[table.index]
    return table


def main() -> None:
    """Train đối chứng (bỏ qua run đã xong), so mọi cặp, ghi CSV và heatmap."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(train_control, [(d, s) for d in DATASETS for s in SEEDS]))
    names = [*STRATEGIES.values(), REINIT]
    members = list(STRATEGIES.values())
    pair_rows, accuracy_rows, overview, matrices = [], [], [], {}
    for dataset in DATASETS:
        tables = [load(dataset, s) for s in SEEDS]
        wrong = [t[names].ne(t.y_true, axis=0) for t in tables]
        matrix = np.full((len(names), len(names)), np.nan)
        per_seed = {}
        for a, b in itertools.combinations(names, 2):
            d = np.array([100 * (t[a] != t[b]).mean() for t in tables])
            both = sum(int((w[a] & w[b]).sum()) for w in wrong)
            either = sum(int((w[a] | w[b]).sum()) for w in wrong)
            per_seed[(a, b)] = d
            matrix[names.index(a), names.index(b)] = matrix[names.index(b), names.index(a)] = d.mean()
            pair_rows.append({"dataset": dataset, "a": a, "b": b, "disagree": d.mean(),
                              "jaccard": both / either if either else np.nan})
        control = per_seed[("NoCL", REINIT)]
        for row in pair_rows:
            if row["dataset"] == dataset and row["b"] != REINIT and row["a"] == "NoCL":
                diff = per_seed[("NoCL", row["b"])] - control
                row["minus_control"] = diff.mean()
                row["p"] = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        matrices[dataset] = matrix
        acc = {n: np.array([100 * (1 - w[n].mean()) for w in wrong]) for n in names}
        for n in names:
            diff = acc[n] - acc["NoCL"]
            accuracy_rows.append({"dataset": dataset, "strategy": n, "accuracy": acc[n].mean(), "std": acc[n].std(ddof=1),
                                  "delta": diff.mean(), "p": wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0})
        all_wrong = sum(int(w[members].all(axis=1).sum()) for w in wrong)
        any_wrong = sum(int(w[members].any(axis=1).sum()) for w in wrong)
        total = sum(len(w) for w in wrong)
        overview.append({"dataset": dataset, "test_rows": total, "any_wrong": any_wrong, "all6_wrong": all_wrong,
                         "shared_share": all_wrong / any_wrong if any_wrong else np.nan,
                         "mean_member_acc": np.mean([acc[n].mean() for n in members]),
                         "oracle_acc": 100 * (1 - all_wrong / total)})
    pairs, accuracy, overview = map(pd.DataFrame, (pair_rows, accuracy_rows, overview))
    pairs.to_csv(OUT / "pairs.csv", index=False, lineterminator="\n")
    accuracy.to_csv(OUT / "accuracy.csv", index=False, lineterminator="\n")
    overview.to_csv(OUT / "overview.csv", index=False, lineterminator="\n")
    print(overview.round(3).to_string(index=False))
    print(accuracy.round(3).to_string(index=False))
    print(pairs[pairs.a == "NoCL"].round(3).to_string(index=False))
    summary = pairs[pairs.b != REINIT].groupby("dataset").agg(disagree_min=("disagree", "min"), disagree_mean=("disagree", "mean"),
                                                              disagree_max=("disagree", "max"), jaccard_mean=("jaccard", "mean"))
    print(summary.round(3).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, dataset in zip(axes.flat, DATASETS):
        m = matrices[dataset]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(np.nanmax(m), 1e-9))
        for (i, j), v in np.ndenumerate(m):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * np.nanmax(m) else "#0b0b0b")
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.axhline(len(members) - 0.5, color="#e34948", lw=1.5)
        ax.axvline(len(members) - 0.5, color="#e34948", lw=1.5)
        ax.set_title(dataset, fontsize=11)
    fig.suptitle("% mẫu test dự đoán khác nhau (trung bình 30 seed); hàng/cột sau vạch đỏ là đối chứng đổi khởi tạo")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "disagreement.png", dpi=120)


if __name__ == "__main__":
    main()
