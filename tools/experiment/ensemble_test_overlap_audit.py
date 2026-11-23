"""E1 - Kiểm toán tĩnh bộ file ensemble của tác giả (DDCL/RealData/ensemble).

Câu hỏi: tập test cố định dùng cho Table 3 (``<tập>_test.csv``) có tách rời file train ensemble (``<tập>.csv``) không?

Làm gì:
  1. Đếm số hàng test (theo giá trị, làm tròn 6 chữ số) xuất hiện trong file train ensemble; so với file ecols đầy đủ.
  2. Tách phần chồng lấn "tự nhiên" (hàng test có >= 2 bản trong dữ liệu gốc, tức là bản sao vốn có của benchmark)
     khỏi phần chồng lấn do cách tạo file. Nếu file train = dữ liệu đầy đủ trừ đúng các hàng test (multiset), thì số
     hàng test nằm trong train chỉ có thể đến từ bản sao tự nhiên.
  3. Kiểm định hai giả thuyết về cách tạo file:
        H_holdout : train = full - test (multiset)  -> chồng lấn tối đa = số hàng test có bản sao trong full.
        H_indep   : train là một mẫu (N - n) hàng rút độc lập khỏi full  -> số hàng test nằm trong train
                    ~ Hypergeometric(N, N - n, n) (xấp xỉ khi có bản sao).
  4. Bộ phân loại "tra bảng" (1-NN, không học gì): dự đoán nhãn của hàng train gần nhất. Accuracy của nó trên
     tập test cho thấy tập test đo khả năng ghi nhớ đến mức nào. So với train là phần bù đúng (full - test).

Chạy (môi trường nhóm):
    ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/ensemble_test_overlap_audit.py
Kết quả: ML_Project_DDDCL/outputs/ensemble_gap/e1_overlap_audit.csv và .md
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]          # ML_Project_DDDCL
AUTHOR = ROOT.parent / "DDCL" / "RealData"
OUT = ROOT / "outputs" / "ensemble_gap"
OUT.mkdir(parents=True, exist_ok=True)

# (tên file ensemble, tên file ecols, Table 3 paper: Standard, DDCL)
DATASETS = [
    ("Haberman", "Haberman", 90.323, 96.774),
    ("Liver_Disorder", "Liver Disorder", 85.294, 97.059),
    ("Pima_Indians_Diabetes", "Pima Indians Diabetes", 87.013, 88.312),
    ("New-Thyroid", "New-Thyroid", 95.455, 100.000),
]
ROUND = 6


def rows(df: pd.DataFrame, with_label: bool = True) -> list[tuple]:
    d = df if with_label else df.drop(columns="class")
    return [tuple(r) for r in d.round(ROUND).values.tolist()]


def complement(full: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """full - test theo multiset (mỗi hàng test bỏ đúng một bản). Giữ nguyên bản sao tự nhiên còn lại."""
    need = Counter(rows(test))
    keep = []
    for i, r in enumerate(rows(full)):
        if need[r] > 0:
            need[r] -= 1
        else:
            keep.append(i)
    assert sum(need.values()) == 0, "có hàng test không nằm trong full"
    return full.iloc[keep].reset_index(drop=True)


def lookup_acc(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """1-NN trên đặc trưng chuẩn hoá min-max theo train: một bộ 'tra bảng' thuần tuý."""
    Xtr, ytr = train.drop(columns="class").to_numpy(float), train["class"].to_numpy()
    Xte, yte = test.drop(columns="class").to_numpy(float), test["class"].to_numpy()
    lo, hi = Xtr.min(0), Xtr.max(0)
    sc = np.where(hi > lo, hi - lo, 1.0)
    knn = KNeighborsClassifier(n_neighbors=1).fit((Xtr - lo) / sc, ytr)
    return float((knn.predict((Xte - lo) / sc) == yte).mean())


def main() -> None:
    recs = []
    for ens, eco, p_std, p_ddcl in DATASETS:
        tr = pd.read_csv(AUTHOR / "ensemble" / f"{ens}.csv")
        te = pd.read_csv(AUTHOR / "ensemble" / f"{ens}_test.csv")
        full = pd.read_csv(AUTHOR / "ecols" / f"{eco}.csv")
        N, n, m = len(full), len(te), len(tr)
        cf, ctr = Counter(rows(full)), Counter(rows(tr))
        trs = set(ctr)
        te_rows = rows(te)
        in_train = sum(r in trs for r in te_rows)
        natural = sum(cf[r] >= 2 for r in te_rows)            # hàng test có bản sao vốn có trong benchmark
        comp = complement(full, te)
        in_comp = sum(r in set(rows(comp)) for r in te_rows)  # chồng lấn còn lại khi tách đúng (chỉ do bản sao)
        # Kiểm định H_indep: X ~ Hypergeom(M=N, K=m, n) ; p hai phía xấp xỉ bằng 2*min(cdf, sf)
        rv = hypergeom(N, m, n)
        p_two = float(min(1.0, 2 * min(rv.cdf(in_train), rv.sf(in_train - 1))))
        # Kiểm định H_holdout: chồng lấn không thể vượt 'natural'
        holdout_possible = in_train <= natural
        maj = te["class"].value_counts().max() / n
        recs.append({
            "dataset": ens, "N_full": N, "n_test": n, "n_train_file": m,
            "train_subset_of_full": not (ctr - cf),
            "train_equals_full_minus_test": ctr == (cf - Counter(te_rows)),
            "test_rows_in_train_file": in_train, "overlap_frac": in_train / n,
            "test_rows_with_natural_duplicate": natural,
            "test_rows_in_proper_complement": in_comp,
            "H_holdout_possible": holdout_possible,
            "E_overlap_under_H_indep": n * m / N, "p_H_indep_two_sided": p_two,
            "test_majority_rate": maj,
            "lookup1NN_acc_author_train": lookup_acc(tr, te),
            "lookup1NN_acc_proper_complement": lookup_acc(comp, te),
            "paper_standard": p_std, "paper_ddcl": p_ddcl,
            "paper_ddcl_as_count": f"{round(p_ddcl / 100 * n)}/{n}",
            "paper_standard_as_count": f"{round(p_std / 100 * n)}/{n}",
        })
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "e1_overlap_audit.csv", index=False)

    lines = ["# E1 - Kiểm toán file ensemble của tác giả", "",
             "| Tập | N | n_test | Hàng test nằm trong file train | Do bản sao tự nhiên | Còn lại nếu tách đúng | "
             "E[chồng lấn] nếu rút độc lập | p (H_indep) | H_holdout khả dĩ? | 1-NN (file tác giả) | 1-NN (tách đúng) | Paper DDCL |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(
            f"| {r['dataset']} | {r['N_full']} | {r['n_test']} | {r['test_rows_in_train_file']} "
            f"({100 * r['overlap_frac']:.1f}%) | {r['test_rows_with_natural_duplicate']} | "
            f"{r['test_rows_in_proper_complement']} | {r['E_overlap_under_H_indep']:.1f} | {r['p_H_indep_two_sided']:.2f} | "
            f"{'có' if r['H_holdout_possible'] else 'KHÔNG'} | {100 * r['lookup1NN_acc_author_train']:.1f} | "
            f"{100 * r['lookup1NN_acc_proper_complement']:.1f} | {r['paper_ddcl']:.3f} ({r['paper_ddcl_as_count']}) |")
    (OUT / "e1_overlap_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
