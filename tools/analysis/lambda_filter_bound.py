"""
Trần của độ chọn lọc khi Self-Paced giữ hoặc loại cả batch.

Gọi r là tỷ lệ nhiễu của batch chứa một mẫu train lấy ngẫu nhiên, A = 1 nếu batch đó bị loại,
rho = E[r], q = P(A = 1). Độ chọn lọc S = P(loại | nhiễu) - P(loại | sạch) = Cov(A, r) / (rho (1 - rho)),
nên |S| <= sigma_r sqrt(q (1 - q)) / (rho (1 - rho)) <= sigma_r / (2 rho (1 - rho)).
Trần được tính riêng ở từng epoch chấm điểm (full) rồi lấy trung bình, giống S.

Đọc `outputs/lambda_filter/<nhánh>_<mức>/<run_id>/filter.json` do `tools/experiment/lambda_filter_run.py` sinh.
Chạy từ gốc repo:

    .\\.venv\\Scripts\\python.exe tools/analysis/lambda_filter_bound.py

Kết quả: `outputs/lambda_filter/bound_runs.csv` (mỗi dòng một run) và `bound_table.csv` (trung bình 30 seed).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS_DIR = Path("outputs/lambda_filter")
ARMS = ["self_paced", "sp_ddcl_density", "sp_ddcl_point", "oracle"]
RATES = [0.0, 0.10, 0.20, 0.30]


def bound_stats(record):
    """
    Độ chọn lọc và trần của nó cho một run.

    Tham số:
        record: nội dung `filter.json`.

    Trả về:
        dict gồm `rho`, `sigma_r` (độ lệch chuẩn tỷ lệ nhiễu giữa các batch, trọng số là cỡ batch),
        `selectivity`, `bound_tight` (dùng q đo được) và `bound_loose` (q = 0,5).
        Mức nhiễu 0 không có mẫu nhiễu nên ba đại lượng sau là NaN.
    """
    share = np.array(record["batch_noise"])
    sizes = np.array(record["batch_size_each"])
    total = sizes.sum()
    rho = record["n_noisy"] / total
    sigma = float(np.sqrt(np.average((share - rho) ** 2, weights=sizes)))
    row = {"rho": float(rho), "sigma_r": sigma, "selectivity": np.nan, "bound_tight": np.nan, "bound_loose": np.nan}
    if record["n_noisy"] == 0:
        return row
    selectivity, bounds = [], []
    for epoch in (e for e in record["spl"] if e["kind"] == "full"):
        s = epoch["noisy_rejected"] / record["n_noisy"] - epoch["clean_rejected"] / record["n_clean"]
        q = (epoch["noisy_rejected"] + epoch["clean_rejected"]) / total
        bound = sigma * np.sqrt(q * (1 - q)) / (rho * (1 - rho))
        assert abs(s) <= bound + 1e-9, f"vượt trần: S={s}, trần={bound}"
        selectivity.append(s)
        bounds.append(bound)
    row.update(selectivity=float(np.mean(selectivity)), bound_tight=float(np.mean(bounds)),
               bound_loose=float(sigma / (2 * rho * (1 - rho))))
    return row


def collect(runs_dir=RUNS_DIR):
    """
    Gom mọi run đã xong ở các mức trong `RATES`.

    Tham số:
        runs_dir: thư mục `runs_dir` của thí nghiệm.

    Trả về:
        DataFrame mỗi dòng một run: `arm`, `rate`, `dataset`, `seed`, `run_dir` và các cột của `bound_stats`.
    """
    rows = []
    for arm in ARMS:
        for rate in RATES:
            for path in sorted((runs_dir / f"{arm}_{round(rate * 100):02d}").glob("*/filter.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                rows.append({**{k: record[k] for k in ("arm", "rate", "dataset", "seed")},
                             "run_dir": path.parent.as_posix(), **bound_stats(record)})
    return pd.DataFrame(rows)


def main():
    runs = collect()
    runs.to_csv(RUNS_DIR / "bound_runs.csv", index=False)
    grouped = runs.drop(columns=["seed", "run_dir"]).groupby(["rate", "dataset", "arm"])
    table = grouped.mean().assign(n=grouped.size()).reset_index()
    table.to_csv(RUNS_DIR / "bound_table.csv", index=False)
    assert (table.n == 30).all(), f"thiếu seed:\n{table[table.n != 30]}"
    print(f"Số run: {len(runs)}")
    for column in ("sigma_r", "bound_tight", "selectivity"):
        print(f"\n== {column}, nhiễu 20%")
        print(table[table.rate == 0.2].pivot(index="dataset", columns="arm", values=column)[ARMS].round(3).to_string())


if __name__ == "__main__":
    main()
