"""Thứ tự học có ảnh hưởng accuracy không? So thứ tự DDCL với thứ tự theo độ khó thật trên dữ liệu tổng hợp.

Dữ liệu train: toy_difficulty_correlation.make_data (2 cụm Gauss, 50 mẫu mỗi lớp, lật 20%, tâm cách 1.6).
Test: 20000 mẫu mới cùng phân phối, nhãn không lật. Mạng MLP 64-32 của nhóm, Adam lr 0.001 eps 1e-7,
batch 32, 200 epoch, không SMOTE, không SPL; chỉ thứ tự mẫu khác nhau (batch cắt một lần, giữ nguyên),
riêng `shuffle` xáo lại mỗi epoch. Khởi tạo trọng số giống nhau giữa các thứ tự trong cùng seed.

Chạy từ thư mục gốc: python tools/experiment/toy_order_effect.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import toy_difficulty_correlation as toy  # noqa: E402

from dddcl.models.mlp import create_mlp_model  # noqa: E402

OUT = Path("outputs/toy_order_effect")
ORDERS = ["shuffle", "ngẫu nhiên cố định", "DDCL Point", "DDCL Density", "thật: dễ -> khó", "thật: khó -> dễ"]
CHECKPOINTS = (5, 20, 50, 200)
SEEDS = range(30)


def test_set(n_per_class: int = 10000) -> tuple[torch.Tensor, np.ndarray]:
    """Tập test lớn, nhãn sạch, cùng hai phân phối Gauss."""
    rng = np.random.default_rng(12345)
    X = np.vstack([rng.multivariate_normal(m, c, n_per_class) for m, c in zip(toy.MEANS, toy.COVS)])
    return torch.tensor(X, dtype=torch.float32), np.repeat([0, 1], n_per_class)


def train(X: np.ndarray, y: np.ndarray, order: str, seed: int, X_test: torch.Tensor, y_test: np.ndarray,
          indices: np.ndarray) -> dict:
    """Huấn luyện theo thứ tự `indices`; trả về {epoch: accuracy test} tại CHECKPOINTS."""
    torch.manual_seed(seed)
    model = create_mlp_model(input_dim=2, num_classes=2, hidden_dims=(64, 32), dropout_rate=0.0, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    inputs, targets = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    out = {}
    for epoch in range(1, max(CHECKPOINTS) + 1):
        model.train()
        current = rng.permutation(len(y)) if order == "shuffle" else indices
        for start in range(0, len(y), 32):
            batch = torch.as_tensor(current[start:start + 32].copy())
            optimizer.zero_grad()
            logits = model(inputs[batch]).reshape(-1)
            torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[batch]).backward()
            optimizer.step()
        if epoch in CHECKPOINTS:
            model.eval()
            with torch.no_grad():
                out[epoch] = float(((model(X_test).reshape(-1) >= 0).numpy() == y_test).mean())
    return out


def main() -> None:
    """Chạy mọi thứ tự trên mọi seed, ghi CSV, in trung bình và so sánh ghép cặp với `ngẫu nhiên cố định`."""
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    X_test_raw, y_test = test_set()
    rows = []
    for seed in SEEDS:
        df = toy.make_data(seed)
        raw, y = df[["x1", "x2"]].to_numpy(), df.y.to_numpy()
        mean, std = raw.mean(axis=0), raw.std(axis=0)
        X = (raw - mean) / std
        X_test = (X_test_raw - torch.tensor(mean, dtype=torch.float32)) / torch.tensor(std, dtype=torch.float32)
        ties = np.random.RandomState(seed).permutation(len(y))
        # density: bin đông trước, trong bin theo khoảng cách tăng dần (như pipeline của nhóm)
        density = np.lexsort((df.point.to_numpy(), df.density.to_numpy()))
        orders = {
            "shuffle": ties,
            "ngẫu nhiên cố định": ties,
            "DDCL Point": np.argsort(df.point.to_numpy(), kind="stable"),
            "DDCL Density": density,
            "thật: dễ -> khó": np.argsort(df.difficulty.to_numpy(), kind="stable"),
            "thật: khó -> dễ": np.argsort(-df.difficulty.to_numpy(), kind="stable"),
        }
        for name in ORDERS:
            for epoch, acc in train(X, y, name, seed, X_test, y_test, orders[name]).items():
                rows.append({"seed": seed, "order": name, "epoch": epoch, "accuracy": acc})
        print("seed", seed, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "per_seed.csv", index=False, lineterminator="\n")
    wide = table.pivot_table(index=["epoch", "seed"], columns="order", values="accuracy")[ORDERS]
    for epoch in CHECKPOINTS:
        block = wide.loc[epoch]
        print(f"\nepoch {epoch}")
        for name in ORDERS:
            diff = block[name] - block["ngẫu nhiên cố định"]
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            print(f"  {name:20s} {100 * block[name].mean():.2f} ± {100 * block[name].std():.2f}   "
                  f"delta {100 * diff.mean():+.2f}  p={p:.4f}")
    X, y = X_test_raw.numpy(), y_test
    from scipy.stats import multivariate_normal
    f = np.stack([multivariate_normal(m, c).pdf(X) for m, c in zip(toy.MEANS, toy.COVS)], axis=1)
    print("\nBayes accuracy:", round(100 * float((f.argmax(axis=1) == y).mean()), 2))


if __name__ == "__main__":
    main()
