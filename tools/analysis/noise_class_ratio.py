"""
Tỷ lệ nhiễu ngẫu nhiên (NCAR) theo thứ tự dễ -> khó, tách theo dataset và lớp, gộp 30 seed.

Curriculum được dựng lại như trong `noise_batch_ratio.py`. Lớp được tính theo hai cách:
    assigned  nhãn sau khi bơm nhiễu (nhãn mà curriculum và mô hình nhìn thấy)
    true      nhãn gốc
Tỷ lệ = tổng số nhãn bị lật / tổng số mẫu của lớp đó tại cùng vị trí, cộng dồn qua các seed.
Không huấn luyện mô hình. Chạy từ thư mục gốc của repo:

    .\\.venv\\Scripts\\python.exe tools/analysis/noise_class_ratio.py

Kết quả trong `outputs/label_noise/class_ratio/`:
    ncar_class_batch.csv    theo từng batch
    ncar_class_fifth.csv    theo từng 20% thứ tự học
    ncar_class_batch.md     bảng đọc theo từng batch (cả batch và từng lớp)
    ncar_class_<kiểu>_20.png  tỷ lệ nhiễu theo batch tại mức 20%
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dddcl.data.splits import get_or_create_split  # noqa: E402
from dddcl.runner import get_dataset_bundle_smart, prepare_processed_split, resolve_split_spec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_batch_ratio import BATCH_SIZE, STRATEGIES, STYLES  # noqa: E402
from noise_difficulty import DATASETS, NOISE_RATES, hardness_positions  # noqa: E402
from noise_generate import NOISE_FUNCTIONS, RAW_CONFIG, SPLIT_CONFIG  # noqa: E402

SEEDS = range(30)
PLOT_RATE = 0.20
OUTPUT_DIR = Path("outputs/label_noise/class_ratio")
FIFTHS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
KEYS = ["dataset", "noise_rate", "strategy", "class_by", "label"]


def sample_table(positions, y, y_noisy):
    """
    Bảng mỗi mẫu train hai dòng (lớp theo nhãn sau nhiễu và theo nhãn gốc).

    Tham số:
        positions: vị trí của từng mẫu trong thứ tự học (0 = học đầu tiên).
        y: nhãn gốc.
        y_noisy: nhãn sau khi bơm nhiễu.

    Trả về:
        DataFrame gồm `class_by`, `label`, `batch` (từ 1), `fifth`, `noisy`.
    """
    batch = positions // BATCH_SIZE + 1
    fifth = np.asarray(FIFTHS)[(5 * positions + 2) // len(y)]
    return pd.concat([pd.DataFrame({"class_by": name, "label": labels, "batch": batch, "fifth": fifth,
                                    "noisy": y != y_noisy})
                      for name, labels in (("assigned", y_noisy), ("true", y))], ignore_index=True)


def collect():
    """Chạy toàn bộ ma trận; trả về số mẫu và số mẫu nhiễu theo batch và theo 20%, đã cộng qua seed."""
    split_spec = resolve_split_spec(SPLIT_CONFIG)
    add_noise = NOISE_FUNCTIONS["ncar"]
    batches, fifths = [], []
    for dataset in DATASETS:
        bundle = get_dataset_bundle_smart(dataset, RAW_CONFIG)
        frames = []
        for seed in SEEDS:
            data = prepare_processed_split(bundle, get_or_create_split(bundle, seed, split_spec, Path("outputs/splits")))
            y = np.asarray(data.y_train)
            for rate in NOISE_RATES:
                y_noisy = add_noise(np.asarray(data.X_train_raw), y, rate, seed)[0]
                for strategy in STRATEGIES:
                    positions = hardness_positions(data, y_noisy, strategy, seed)
                    frames.append(sample_table(positions, y, y_noisy).assign(
                        dataset=dataset, noise_rate=rate, strategy=strategy))
        samples = pd.concat(frames, ignore_index=True)
        for position, store in (("batch", batches), ("fifth", fifths)):
            store.append(samples.groupby([*KEYS, position]).noisy.agg(n_samples="size", n_noisy="sum").reset_index())
        print(dataset, "done", flush=True)
    tables = []
    for store in (batches, fifths):
        table = pd.concat(store, ignore_index=True)
        table["samples_per_seed"] = table.n_samples / len(SEEDS)
        table["noise_pct"] = 100 * table.n_noisy / table.n_samples
        tables.append(table)
    return tables


def plot(table, class_by):
    """Vẽ tỷ lệ nhiễu theo batch tại mức `PLOT_RATE`: hàng là lớp, cột là dataset."""
    part = table[(table.noise_rate == PLOT_RATE) & (table.class_by == class_by)]
    labels = sorted(part.label.unique())
    fig, axes = plt.subplots(len(labels), len(DATASETS), figsize=(18, 6.5), sharey=True, squeeze=False)
    kind = "nhãn sau nhiễu" if class_by == "assigned" else "nhãn gốc"
    for row, label in enumerate(labels):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            for strategy, (name, color, marker) in STYLES.items():
                values = part[(part.dataset == dataset) & (part.label == label) & (part.strategy == strategy)]
                ax.plot(values.batch, values.noise_pct, color=color, marker=marker, markersize=4, label=name)
            ax.axhline(100 * PLOT_RATE, color="#404040", linestyle="--", linewidth=1, label="Mức nhiễu đặt")
            ax.grid(axis="y", color="#ebebeb")
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(dataset)
            if col == 0:
                ax.set_ylabel(f"Lớp {label} ({kind})\nTỷ lệ nhiễu (%)")
            if row == len(labels) - 1:
                ax.set_xlabel("Batch (dễ → khó)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT_DIR / f"ncar_class_{class_by}_20.png", dpi=150)
    plt.close(fig)


def write_batch_report(table):
    """
    Ghi bảng markdown tỷ lệ nhiễu (%) của từng batch: cả batch và từng lớp (nhãn sau nhiễu).

    Tham số:
        table: bảng theo batch do `collect` trả về.
    """
    part = table[table.class_by == "assigned"]
    whole = part.groupby(["dataset", "noise_rate", "strategy", "batch"])[["n_samples", "n_noisy"]].sum().reset_index()
    whole = whole.assign(label="all", samples_per_seed=whole.n_samples / len(SEEDS),
                         noise_pct=100 * whole.n_noisy / whole.n_samples)
    part = pd.concat([whole, part.astype({"label": str})], ignore_index=True)
    groups = [("all", "Cả batch"), ("0", "Lớp 0"), ("1", "Lớp 1")]
    short = {"no_curriculum": "NC", "ddcl_density": "Density", "ddcl_point": "Point"}
    columns = [(label, strategy) for label, _ in groups for strategy in STRATEGIES]
    header = ["Batch"] + [f"{title} {short[strategy]}" for _, title in groups for strategy in STRATEGIES]
    lines = ["# Tỷ lệ nhiễu NCAR (%) của từng batch, dễ → khó, gộp 30 seed", "",
             "Lớp là nhãn sau nhiễu. NC = No Curriculum. `*` = dưới 4 mẫu mỗi seed; `—` = không có mẫu."]
    for dataset in DATASETS:
        for rate in NOISE_RATES:
            sub = part[(part.dataset == dataset) & (part.noise_rate == rate)].set_index(["label", "strategy", "batch"])
            lines += ["", f"## {dataset}, mức tiêm {rate:.0%}", "", "| " + " | ".join(header) + " |",
                      "|" + "---|" * len(header)]
            for batch in range(1, sub.index.get_level_values("batch").max() + 1):
                cells = [str(batch)]
                for label, strategy in columns:
                    if (label, strategy, batch) not in sub.index:
                        cells.append("—")
                        continue
                    row = sub.loc[(label, strategy, batch)]
                    cells.append(f"{row.noise_pct:.1f}" + ("*" if row.samples_per_seed < 4 else ""))
                lines.append("| " + " | ".join(cells) + " |")
    (OUTPUT_DIR / "ncar_class_batch.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    """Ghi hai file CSV, vẽ hai hình và in bảng tại mức `PLOT_RATE`."""
    batches, fifths = collect()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    batches.to_csv(OUTPUT_DIR / "ncar_class_batch.csv", index=False)
    fifths.to_csv(OUTPUT_DIR / "ncar_class_fifth.csv", index=False)
    write_batch_report(batches)
    pd.set_option("display.width", 200)
    top = fifths[fifths.noise_rate == PLOT_RATE]
    for class_by in ("assigned", "true"):
        plot(batches, class_by)
        part = top[top.class_by == class_by]
        for column in ("noise_pct", "samples_per_seed"):
            print(f"\n{class_by}: {column}, mức {PLOT_RATE:.0%}")
            wide = part.pivot_table(index=["dataset", "label", "strategy"], columns="fifth", values=column)
            print(wide[FIFTHS].round(1).to_string())
    print("\nCả epoch, theo mức nhiễu và lớp")
    total = fifths[fifths.strategy == "no_curriculum"].groupby(["class_by", "dataset", "label", "noise_rate"])[
        ["n_samples", "n_noisy"]].sum()
    total["pct"] = 100 * total.n_noisy / total.n_samples
    total["per_seed"] = total.n_samples / len(SEEDS)
    print(total[["pct", "per_seed"]].round(1).unstack("noise_rate").to_string())


if __name__ == "__main__":
    main()
