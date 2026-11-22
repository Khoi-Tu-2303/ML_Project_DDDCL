"""Tổng hợp E6 thành bảng markdown: outputs/ensemble_gap/e6_split_stats.md"""
from pathlib import Path
import json
import pandas as pd

G = Path(__file__).resolve().parents[2] / "outputs" / "ensemble_gap"
D = G / "e6_split_stats"
names = ["Haberman", "Liver_Disorder", "Pima_Indians_Diabetes", "New-Thyroid"]
df = pd.concat([pd.read_csv(D / f"{n}.csv") for n in names])
st = {n: json.loads((D / f"e6_static_{n}.json").read_text(encoding="utf-8")) for n in names}
m = lambda s: f"{s.mean():.1f}"  # noqa: E731
L = ["# E6 - Thống kê train / val / test của code tác giả và số hàng chồng lấn", ""]

L += ["## 1. Mức file (ensemble): test_ensemble vs train_ensemble", "",
      "| Tập | N đầy đủ | Train file | Test file | Bản sao vốn có trong N (hàng thừa) | Hàng test có giá trị trong train file (naive) | Hàng test có giá trị DUY NHẤT trong N | Trong đó nằm trong train file (definite) | Chặn dưới hàng vật lý dùng chung (pigeonhole) |",
      "|---|---|---|---|---|---|---|---|---|"]
for n in names:
    s = st[n]
    L.append(f"| {n} | {s['N_full']} | {s['n_train_file']} | {s['n_test']} | {s['n_extra_copies_in_full']} | "
             f"{s['test_rows_value_in_train_file_naive']} | {s['test_rows_unique_in_full']} | "
             f"{s['test_rows_unique_in_full_and_in_train_file_definite']} | {s['pigeonhole_min_shared_physical_rows']} |")

for strat in ("NO_CL",):
    e = df[(df["mode"] == "ensemble") & (df.strategy == strat)]
    L += ["", f"## 2. Chế độ ensemble của tác giả, chiến lược {strat} (không SMOTE): trung bình {e.seed.nunique()} seed", "",
          "| Tập | Train file | Val (20% ngẫu nhiên) | training_df | Hàng thực sự học / epoch (sau drop_remainder) | Test | Test ∩ training_df | (definite) | Test ∩ chỉ val | Test không ở train lẫn val | Test chỉ nằm ở phần đuôi bị rơi | Test ∩ hàng thực sự học | (definite) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        x = e[e.dataset == n]
        L.append(f"| {n} | {m(x.n_train_file)} | {m(x.n_val)} | {m(x.n_training_df)} | {m(x.n_effective_train_rows)} | "
                 f"{m(x.n_test)} | {m(x.test_in_training_df)} | {m(x.test_in_training_df_def)} | {m(x.test_in_val_only)} | "
                 f"{m(x.test_in_neither_train_nor_val)} | {m(x.test_in_dropped_tail_only)} | "
                 f"{m(x.test_in_effective_train)} | {m(x.test_in_effective_train_def)} |")

s_ = df[(df["mode"] == "single") & (df.strategy == "NO_CL")]
L += ["", "## 3. ĐỐI CHỨNG: chế độ đơn lẻ `train_and_predict` của tác giả (chia theo chỉ số hàng, NO_CL)", "",
      "| Tập | N | Val | training_df | Test | Test ∩ training_df | Val ∩ training_df | (val, definite) |",
      "|---|---|---|---|---|---|---|---|"]
for n in names:
    x = s_[s_.dataset == n]
    L.append(f"| {n} | {m(x.n_train_file)} | {m(x.n_val)} | {m(x.n_training_df)} | {m(x.n_test)} | "
             f"{m(x.test_in_training_df)} | {m(x.val_value_in_training_df)} | {m(x.val_unique_in_full_and_in_training_df)} |")

L += ["", "## 4. Mọi chiến lược, ensemble (SMOTE đổi kích thước train của 4 chiến lược curriculum): trung bình", "",
      "| Tập | Chiến lược | Train file | training_df | Hàng thực sự học | Test ∩ training_df | Test ∩ hàng thực sự học |", "|---|---|---|---|---|---|---|"]
e = df[df["mode"] == "ensemble"]
for n in names:
    for strat, x in e[e.dataset == n].groupby("strategy", sort=False):
        L.append(f"| {n} | {strat} | {m(x.n_train_file)} | {m(x.n_training_df)} | {m(x.n_effective_train_rows)} | "
                 f"{m(x.test_in_training_df)} | {m(x.test_in_effective_train)} |")
(G / "e6_split_stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
