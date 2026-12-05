"""Mọi cách chấm độ khó có làm tăng accuracy không? Hai cách dùng điểm, trên dữ liệu tổng hợp của toy_order_effect.

Điểm (cao = khó): ngẫu nhiên, DDCL Point, DDCL Density, KDE chỉ lớp mình, hậu nghiệm KDE / Gauss / kNN
(10-fold, không mẫu nào tự ước lượng mình) và độ khó thật.
Lịch:
  fixed    sắp dễ -> khó một lần, batch 32 giữ nguyên, lặp lại mọi epoch (như Static DDCL).
  growing  epoch 1 chỉ học 30% mẫu dễ nhất, tập tăng tuyến tính tới 100% ở epoch 100; xáo trong tập mỗi epoch.
Mỗi lịch so ghép cặp với chính nó khi điểm là ngẫu nhiên (cùng số bước cập nhật). `shuffle` là mốc không curriculum.

Chạy từ thư mục gốc: python tools/experiment/toy_order_scores.py
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "analysis")]
import density_difficulty as dens  # noqa: E402
import toy_difficulty_correlation as toy  # noqa: E402
from toy_order_effect import test_set  # noqa: E402

from dddcl.models.mlp import create_mlp_model  # noqa: E402

OUT = Path("outputs/toy_order_scores")
SCORES = ["ngẫu nhiên", "DDCL Point", "DDCL Density", "KDE lớp mình", "KDE hậu nghiệm", "Gauss hậu nghiệm",
          "kNN hậu nghiệm", "độ khó thật"]
EPOCHS, FULL_AT, START = 200, 100, 0.3


def difficulty_scores(df: pd.DataFrame, seed: int) -> dict:
    """Mọi điểm độ khó của một tập train."""
    X, y = df[["x1", "x2"]].to_numpy(), df.y.to_numpy()
    found = {}
    for fit, held in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        for name, value in dens.density_scores(X[fit], y[fit], X[held], y[held]).items():
            found.setdefault(name, np.empty(len(y)))[held] = value
    # density: bin đông trước, trong bin theo khoảng cách (quy về hạng để dùng chung cách sắp)
    density_rank = np.empty(len(y))
    density_rank[np.lexsort((df.point.to_numpy(), df.density.to_numpy()))] = np.arange(len(y))
    return {
        "ngẫu nhiên": np.random.RandomState(seed).permutation(len(y)).astype(float),
        "DDCL Point": df.point.to_numpy(), "DDCL Density": density_rank, "KDE lớp mình": found["KDE own"],
        "KDE hậu nghiệm": found["KDE posterior"], "Gauss hậu nghiệm": found["Gauss posterior"],
        "kNN hậu nghiệm": found["kNN posterior"], "độ khó thật": df.difficulty.to_numpy(),
    }


def run_seed(seed: int) -> list[dict]:
    """Huấn luyện mọi (lịch, điểm) của một seed; trả về accuracy test ở epoch cuối."""
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    df = toy.make_data(seed)
    raw, y = df[["x1", "x2"]].to_numpy(), df.y.to_numpy()
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    X_test_raw, y_test = test_set()
    X_test = (X_test_raw - torch.tensor(mean, dtype=torch.float32)) / torch.tensor(std, dtype=torch.float32)
    inputs = torch.tensor((raw - mean) / std, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    scores = difficulty_scores(df, seed)
    jobs = [("shuffle", "không curriculum")] + [(s, n) for s in ("fixed", "growing") for n in SCORES]
    rows = []
    for schedule, name in jobs:
        order = np.argsort(scores[name], kind="stable") if schedule != "shuffle" else np.arange(len(y))
        torch.manual_seed(seed)
        model = create_mlp_model(input_dim=2, num_classes=2, hidden_dims=(64, 32), dropout_rate=0.0, seed=seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
        rng = np.random.default_rng(seed)
        for epoch in range(EPOCHS):
            if schedule == "fixed":
                current = order
            elif schedule == "growing":
                share = min(1.0, START + (1 - START) * epoch / (FULL_AT - 1))
                current = rng.permutation(order[:int(round(share * len(y)))])
            else:
                current = rng.permutation(len(y))
            for start in range(0, len(current), 32):
                batch = torch.as_tensor(current[start:start + 32].copy())
                optimizer.zero_grad()
                logits = model(inputs[batch]).reshape(-1)
                torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[batch]).backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            acc = float(((model(X_test).reshape(-1) >= 0).numpy() == y_test).mean())
        rows.append({"seed": seed, "schedule": schedule, "score": name, "accuracy": 100 * acc})
    return rows


def main() -> None:
    """Chạy 30 seed song song, ghi CSV và in bảng so sánh."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        table = pd.DataFrame([row for rows in pool.map(run_seed, range(30)) for row in rows])
    table.to_csv(OUT / "per_seed.csv", index=False, lineterminator="\n")
    base = table[table.schedule == "shuffle"].set_index("seed").accuracy
    print(f"shuffle (không curriculum): {base.mean():.2f} ± {base.std():.2f}")
    for schedule in ("fixed", "growing"):
        wide = table[table.schedule == schedule].pivot(index="seed", columns="score", values="accuracy")
        print(f"\n{schedule}")
        for name in SCORES:
            d_random, d_shuffle = wide[name] - wide["ngẫu nhiên"], wide[name] - base
            p1 = wilcoxon(d_random).pvalue if np.any(d_random != 0) else 1.0
            p2 = wilcoxon(d_shuffle).pvalue if np.any(d_shuffle != 0) else 1.0
            print(f"  {name:18s} {wide[name].mean():.2f} ± {wide[name].std():.2f} | vs ngẫu nhiên "
                  f"{d_random.mean():+.2f} p={p1:.4f} | vs shuffle {d_shuffle.mean():+.2f} p={p2:.4f}")


if __name__ == "__main__":
    main()
