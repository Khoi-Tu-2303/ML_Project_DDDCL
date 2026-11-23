"""E3 - Chiều ngược lại: mô hình của NHÓM dưới giao thức của tác giả.

Nếu khoảng cách Table 3 là do giao thức chứ không do code, thì chính mạng của nhóm (create_mlp_model 64-32 ReLU,
Adam 1e-3, batch 32, 600 epoch) + SVM RBF (C=1, gamma=scale) + luật hòa phiếu của nhóm phải:
  * đạt mức của paper khi dùng file train/test ensemble của tác giả (giao thức A);
  * rơi về mức của nhóm khi train là phần bù đúng (B) hoặc khi chia phân tầng 70/20/10 như nhóm (G).

Ba giao thức, mỗi giao thức 10 seed, test ĐÚNG như sau:
  A  author     : train = ensemble/<tập>.csv, test = ensemble/<tập>_test.csv (cố định)
  B  complement : train = full - test (multiset), test = ensemble/<tập>_test.csv (cố định)
  G  group      : chia phân tầng 70/20/10 mới theo seed trên file đầy đủ (giống pipeline nhóm)
Ở A và B, 20% file train được bỏ ra làm validation ngẫu nhiên (giống code tác giả), mạng chỉ học 80% còn lại.
Validation không dùng để chọn mô hình (giống cả hai code): lấy trọng số ở epoch cuối.

Chạy (môi trường nhóm):
    ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/experiment/group_model_author_protocols.py
Kết quả: outputs/ensemble_gap/e3_group_model_protocols.csv (mỗi dòng: tập, giao thức, seed, các accuracy)
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dddcl.ensemble import hard_voting_with_tie_break  # noqa: E402
from dddcl.models.mlp import create_mlp_model           # noqa: E402

torch.set_num_threads(1)
AUTHOR = ROOT.parent / "DDCL" / "RealData"
OUT = ROOT / "outputs" / "ensemble_gap"
DATASETS = {"Haberman": "Haberman", "Liver_Disorder": "Liver Disorder",
            "Pima_Indians_Diabetes": "Pima Indians Diabetes", "New-Thyroid": "New-Thyroid"}
SEEDS = range(10)
EPOCHS = 600
ROUND = 6


def rows(df):
    return [tuple(r) for r in df.round(ROUND).values.tolist()]


def complement(full, test):
    need = Counter(rows(test))
    keep = []
    for i, r in enumerate(rows(full)):
        if need[r] > 0:
            need[r] -= 1
        else:
            keep.append(i)
    return full.iloc[keep].reset_index(drop=True)


def train_nn(X, y, n_classes, seed):
    torch.manual_seed(seed)
    model = create_mlp_model(input_dim=X.shape[1], num_classes=n_classes, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    if n_classes == 2:
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        loss_fn = torch.nn.BCEWithLogitsLoss()
    else:
        yt = torch.tensor(y, dtype=torch.long)
        loss_fn = torch.nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


def predict_nn(model, X, n_classes):
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
    return (out[:, 0] > 0).long().numpy() if n_classes == 2 else out.argmax(1).numpy()


def main() -> None:
    recs = []
    for ens, eco in DATASETS.items():
        full = pd.read_csv(AUTHOR / "ecols" / f"{eco}.csv")
        fixed_test = pd.read_csv(AUTHOR / "ensemble" / f"{ens}_test.csv")
        author_train = pd.read_csv(AUTHOR / "ensemble" / f"{ens}.csv")
        comp_train = complement(full, fixed_test)
        classes = sorted(full["class"].unique())
        nc = len(classes)
        for proto in ("A", "B", "G"):
            for seed in SEEDS:
                rng = np.random.RandomState(seed)
                if proto in ("A", "B"):
                    file_train = author_train if proto == "A" else comp_train
                    val = file_train.sample(frac=0.2, random_state=rng)
                    tr = file_train.drop(val.index)
                    te = fixed_test
                else:
                    idx = np.arange(len(full))
                    tr_i, rest = train_test_split(idx, test_size=0.3, stratify=full["class"], random_state=seed)
                    _, te_i = train_test_split(rest, test_size=1 / 3, stratify=full["class"].iloc[rest],
                                               random_state=seed)
                    tr, te = full.iloc[tr_i], full.iloc[te_i]
                    file_train = tr
                sc = StandardScaler().fit(tr.drop(columns="class"))
                Xtr, ytr = sc.transform(tr.drop(columns="class")), tr["class"].to_numpy()
                Xte, yte = sc.transform(te.drop(columns="class")), te["class"].to_numpy()
                model = train_nn(Xtr, ytr, nc, seed)
                p_nn = predict_nn(model, Xte, nc)
                svm = SVC(C=1.0, kernel="rbf", gamma="scale").fit(Xtr, ytr)
                p_svm = svm.predict(Xte)
                votes = np.stack([p_nn, p_svm], axis=1)
                prior = dict(zip(*np.unique(ytr, return_counts=True)))
                p_std_group, ties = hard_voting_with_tie_break(votes, train_class_prior=prior)
                p_std_author = pd.DataFrame(votes).mode(axis="columns")[0].to_numpy()  # luật mode()[0] của tác giả
                seen_tr = set(rows(tr.drop(columns="class")))
                seen = np.array([r in seen_tr for r in rows(te.drop(columns="class"))])
                ok = p_nn == yte
                recs.append({
                    "dataset": ens, "protocol": proto, "seed": seed, "n_train_used": len(tr), "n_test": len(te),
                    "frac_test_trained_on": float(seen.mean()),
                    "nn_acc": ok.mean(), "nn_train_acc": float((predict_nn(model, Xtr, nc) == ytr).mean()),
                    "nn_acc_on_trained_rows": ok[seen].mean() if seen.any() else np.nan,
                    "nn_acc_on_unseen_rows": ok[~seen].mean() if (~seen).any() else np.nan,
                    "svm_acc": float((p_svm == yte).mean()),
                    "std_ens_acc_group_tie": float((p_std_group == yte).mean()),
                    "std_ens_acc_author_tie": float((p_std_author == yte).mean()),
                    "ties": int(ties),
                })
                r = recs[-1]
                print(f"{ens:22s} {proto} s{seed}: nn={r['nn_acc']:.3f} (trained-rows {r['nn_acc_on_trained_rows']:.3f}, "
                      f"unseen {r['nn_acc_on_unseen_rows']:.3f}) svm={r['svm_acc']:.3f} "
                      f"std(group tie)={r['std_ens_acc_group_tie']:.3f} std(author tie)={r['std_ens_acc_author_tie']:.3f}",
                      flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "e3_group_model_protocols.csv", index=False)
    summ = df.groupby(["dataset", "protocol"]).agg(
        frac_trained=("frac_test_trained_on", "mean"), nn=("nn_acc", "mean"), nn_sd=("nn_acc", "std"),
        nn_trained_rows=("nn_acc_on_trained_rows", "mean"), nn_unseen=("nn_acc_on_unseen_rows", "mean"),
        svm=("svm_acc", "mean"), std_group=("std_ens_acc_group_tie", "mean"),
        std_author=("std_ens_acc_author_tie", "mean"), nn_train_acc=("nn_train_acc", "mean"))
    (summ * 1).round(4).to_csv(OUT / "e3_group_model_protocols_summary.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
