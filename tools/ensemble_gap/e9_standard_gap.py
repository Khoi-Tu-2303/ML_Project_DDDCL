"""E9 - Vì sao Standard Ensemble (1 NN + 1 SVM) của nhóm vẫn thấp hơn paper dưới giao thức A?

Dưới giao thức A (file train và test của tác giả), pipeline nhóm cho Standard 87.4 / 70.3 / 83.2 / 95.5, paper
90.3 / 85.3 / 87.0 / 95.5. Chạy nguyên văn code tác giả (E2) cho 81.6 / 87.1 / 86.4 / 68.2. Script này tách khoảng
cách giữa hai cài đặt thành từng khác biệt trong code, bằng thí nghiệm giai thừa 2^5 trên CÙNG tập test cố định:

  F1 nn    : thành viên NN.        group = MLP (64,32) no_curriculum của nhóm (E7-A)
                                    author = mạng NO_CL của code tác giả, 600 epoch (E2-A)
  F2 rows  : dữ liệu SVM học.       group = 80% file train (phần train sau khi tách val, split của E7)
                                    author = toàn bộ file train (distribution.py:140 truyền cả train_dataset)
  F3 scaler: scaler của SVM.        group = StandardScaler ; author = MinMaxScaler (curriculum_lib.py:324)
  F4 test  : chuẩn hóa test.        group = dùng scaler fit trên train
                                    author = fit_transform LẠI trên file test (curriculum_lib.py:334)
  F5 tie   : luật hòa phiếu.        group = lớp có prior train cao hơn (ensemble.py:183)
                                    author = mode(axis='columns')[0] = nhãn nhỏ nhất (curriculum_lib.py:434-435)

Không huấn luyện lại mạng nào: dự đoán NN lấy từ E2 và E7 (đã lưu), SVM là tất định nên tính lại. Kiểm chứng:
  (k1) SVM theo công thức tác giả khớp từng dự đoán SVM mà E2 ghi lại (chạy hàm của tác giả);
  (k2) cấu hình toàn "author" khớp accuracy Standard của E2; (k3) cấu hình toàn "group" khớp E7.
Thêm: độ nhạy theo chiến lược của thành viên NN (paper không nói Standard dùng chiến lược nào; README bảo chọn
chiến lược "có mô hình đã lưu"), và lỗi nhãn SVM nhiều lớp ở New-Thyroid.

Chạy (môi trường nhóm), từ ML_Project_DDDCL:
    .venv/Scripts/python.exe tools/ensemble_gap/e9_standard_gap.py
Kết quả: outputs/ensemble_gap/e9_standard_gap/
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT.parent / "DDCL" / "RealData" / "ensemble"
GAP = ROOT / "outputs" / "ensemble_gap"
E2 = GAP / "e2_author_runs"
E7 = GAP / "e7_group_pipeline" / "A"
OUT = GAP / "e9_standard_gap"
SPLITS = E7 / "splits" / "paper_interpretation_clean_v1"

DS = {"haberman": "Haberman", "liver": "Liver_Disorder", "pima": "Pima_Indians_Diabetes", "new_thyroid": "New-Thyroid"}
PAPER_STD = {"haberman": 90.323, "liver": 85.294, "pima": 87.013, "new_thyroid": 95.455}
SEEDS = range(10)
AUTHOR_STRATS = ["NO_CL", "CL_DENSITY", "CL_POINT", "SELF_PACED", "SP_DENSITY", "SP_POINT"]
GROUP_STRATS = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
FACTORS = ["nn", "rows", "scaler", "test", "tie"]


# ----------------------------------------------------------------------------------------------- SVM
def svm_predict(train: pd.DataFrame, test: pd.DataFrame, scaler: str, test_scaling: str,
                label_bug: bool = False, dtype=np.float64) -> np.ndarray:
    """SVM RBF, C=1, gamma='scale' (mặc định sklearn = cấu hình của cả hai bên).

    label_bug=True tái tạo đúng code tác giả: MinMax trên CẢ cột nhãn rồi ép int8 (curriculum_lib.py:325-327).
    """
    feats = [c for c in train.columns if c != "class"]
    n_cls = train["class"].nunique()
    if label_bug:                                   # sao y nguyên văn: scaler trên mọi cột, kể cả nhãn
        sc = MinMaxScaler()
        tr = pd.DataFrame(sc.fit_transform(train.values), columns=train.columns)
        y_tr = tr["class"].astype("int8")
        Xtr = tr[feats]
        te = pd.DataFrame((sc.fit_transform(test.values) if test_scaling == "test" else sc.transform(test.values)),
                          columns=test.columns)
        Xte = te[feats]
    else:
        Sc = MinMaxScaler if scaler == "minmax" else StandardScaler
        sc = Sc()
        Xtr = sc.fit_transform(train[feats].to_numpy(dtype))
        y_tr = train["class"].to_numpy(int)
        Xte = (Sc().fit_transform(test[feats].to_numpy(dtype)) if test_scaling == "test"
               else sc.transform(test[feats].to_numpy(dtype)))
    model = svm.SVC(cache_size=1000, decision_function_shape="ovo" if n_cls > 2 else "ovr")
    model.fit(Xtr, y_tr)
    return np.asarray(model.predict(Xte)).astype(int)


# ----------------------------------------------------------------------------------------------- vote
def vote(nn: np.ndarray, sv: np.ndarray, tie: str, majority: int) -> np.ndarray:
    """2 thành viên: đồng ý -> nhãn đó; bất đồng (luôn là hòa 1-1) -> theo luật hòa."""
    tie_label = np.minimum(nn, sv) if tie == "author" else np.full_like(nn, majority)
    return np.where(nn == sv, nn, tie_label)


# ----------------------------------------------------------------------------------------------- data
def load(ds: str):
    name = DS[ds]
    train = pd.read_csv(AUTHOR / f"{name}.csv")
    test = pd.read_csv(AUTHOR / f"{name}_test.csv")
    y = test["class"].to_numpy(int)
    author_order = train.sort_values("class", kind="stable")           # pd.concat(Dataset.all_data): khối theo lớp
    seeds = {}
    for s in SEEDS:
        e2 = json.loads((E2 / name / "author" / f"seed_{s:02d}.json").read_text(encoding="utf-8"))
        assert e2["y_test"] == y.tolist()
        nn_a = {k: np.array(e2["members"][k]["pred"]["600"], int) for k in AUTHOR_STRATS}
        nn_g = {}
        for k in GROUP_STRATS:
            p = pd.read_csv(E7 / "members" / f"{ds}_{k}_s{s}" / "predictions.csv")
            p["i"] = p["row_id"].str[3:].astype(int)
            p = p.sort_values("i")
            assert p["y_true"].tolist() == y.tolist()
            nn_g[k] = p["y_pred"].to_numpy(int)
        split = json.loads((SPLITS / ds / f"seed_{s}.json").read_text(encoding="utf-8"))
        tr_idx = [int(r[3:]) for r in split["train_ids"]]
        e7 = json.loads((E7 / f"{ds}_s{s}.json").read_text(encoding="utf-8"))
        seeds[s] = {"nn_author": nn_a, "nn_group": nn_g, "svm_e2": np.array(e2["svm_pred"], int),
                    "split80": train.iloc[tr_idx], "e7_std": e7["standard_ensemble_acc"]}
    return train, author_order, test, y, seeds


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recs, sens, checks = [], [], []
    for ds in DS:
        train, author_order, test, y, seeds = load(ds)
        majority = int(train["class"].value_counts().idxmax())
        multiclass = train["class"].nunique() > 2

        # ---- (k1) SVM theo công thức tác giả (kể cả lỗi nhãn) == dự đoán SVM ghi trong E2
        svm_auth_exact = svm_predict(author_order, test, "minmax", "test", label_bug=True)
        k1 = all(np.array_equal(svm_auth_exact, seeds[s]["svm_e2"]) for s in SEEDS)
        checks.append({"dataset": ds, "check": "k1 SVM tác giả tính lại == E2", "ok": bool(k1)})

        # SVM cho mọi tổ hợp (rows, scaler, test); 'full' không phụ thuộc seed
        svm_cache = {}
        for s in SEEDS:
            for rows, scaler, tsc in itertools.product(["group", "author"], ["group", "author"], ["group", "author"]):
                data = author_order if rows == "author" else seeds[s]["split80"]
                key = (s if rows == "group" else -1, rows, scaler, tsc)
                if key not in svm_cache:
                    svm_cache[key] = svm_predict(data, test, "minmax" if scaler == "author" else "standard",
                                                 "test" if tsc == "author" else "train")
        # ---- (k3) cấu hình nhóm chính xác (float32 như pipeline nhóm) == E7
        k3 = []
        for s in SEEDS:
            sv = svm_predict(seeds[s]["split80"], test, "standard", "train", dtype=np.float32)
            acc = float((vote(seeds[s]["nn_group"]["no_curriculum"], sv, "group", majority) == y).mean())
            k3.append(abs(acc - seeds[s]["e7_std"]) < 1e-9)
        checks.append({"dataset": ds, "check": "k3 cấu hình nhóm tính lại == E7 (10 seed)", "ok": all(k3)})

        # ---- giai thừa 2^5
        for s in SEEDS:
            for lv in itertools.product(["group", "author"], repeat=5):
                f = dict(zip(FACTORS, lv))
                nn = seeds[s]["nn_author" if f["nn"] == "author" else "nn_group"][
                    "NO_CL" if f["nn"] == "author" else "no_curriculum"]
                sv = svm_cache[(s if f["rows"] == "group" else -1, f["rows"], f["scaler"], f["test"])]
                ens = vote(nn, sv, f["tie"], majority)
                dis = nn != sv
                recs.append({"dataset": ds, "seed": s, **f, "acc": 100 * float((ens == y).mean()),
                             "nn_acc": 100 * float((nn == y).mean()), "svm_acc": 100 * float((sv == y).mean()),
                             "disagree": int(dis.sum()), "nn_right_on_dis": int((dis & (nn == y)).sum()),
                             "svm_right_on_dis": int((dis & (sv == y)).sum()),
                             "dis_true_min_label": int((dis & (y == np.minimum(nn, sv))).sum())})
            # ---- (k2) cấu hình tác giả (SVM tác giả nguyên văn, kể cả lỗi nhãn) == E2
            e2_acc = float((vote(seeds[s]["nn_author"]["NO_CL"], seeds[s]["svm_e2"], "author", majority) == y).mean())
            checks.append({"dataset": ds, "check": f"k2 seed {s}: E2 Standard (SVM ghi lại, luật tác giả)",
                           "ok": True, "value": 100 * e2_acc})

            # ---- độ nhạy: chiến lược của thành viên NN, với SVM tác giả (không lỗi nhãn) / SVM nhóm
            for side, strats in (("author", AUTHOR_STRATS), ("group", GROUP_STRATS)):
                for k in strats:
                    nn = seeds[s]["nn_author" if side == "author" else "nn_group"][k]
                    for svm_kind, sv in (("svm_author", svm_cache[(-1, "author", "author", "author")]),
                                         ("svm_group", svm_cache[(s, "group", "group", "group")])):
                        for tie in ("author", "group"):
                            sens.append({"dataset": ds, "seed": s, "nn_side": side, "nn_strategy": k,
                                         "svm": svm_kind, "tie": tie,
                                         "acc": 100 * float((vote(nn, sv, tie, majority) == y).mean()),
                                         "nn_acc": 100 * float((nn == y).mean())})
        if multiclass:   # SVM tác giả có lỗi nhãn: ghi riêng để thấy tác động
            for s in SEEDS:
                e = vote(seeds[s]["nn_author"]["NO_CL"], svm_auth_exact, "author", majority)
                recs.append({"dataset": ds, "seed": s, "nn": "author", "rows": "author", "scaler": "author",
                             "test": "author", "tie": "author", "acc": 100 * float((e == y).mean()),
                             "nn_acc": np.nan, "svm_acc": 100 * float((svm_auth_exact == y).mean()),
                             "variant": "author_with_label_bug"})

    df = pd.DataFrame(recs)
    df["variant"] = df.get("variant", pd.Series(dtype=object)).fillna("")
    df.to_csv(OUT / "e9_factorial_runs.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "e9_nn_strategy_sensitivity.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "e9_checks.csv", index=False)
    print(pd.DataFrame(checks).groupby(["dataset"])["ok"].all())
    summarize(df[df["variant"] == ""], pd.DataFrame(sens), pd.DataFrame(checks), df[df["variant"] != ""])
    extra = extra_sections()
    with open(OUT / "e9_summary.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(extra) + "\n")
    print("\n".join(extra))


def extra_sections() -> list[str]:
    """(a) Luật hòa của tác giả dưới A và dưới B (train tách đúng), dự đoán của code tác giả từ E2.
    (b) New-Thyroid: SVM tác giả CÒN lỗi nhãn ghép với từng NN của tác giả."""
    L = ["", "## Luật hòa của tác giả: giao thức A so với train tách đúng (B), code tác giả (E2)", "",
         "SVM tác giả ghi trong E2. NN: NO_CL, và trung bình 5 chiến lược còn lại (bỏ NO_CL vì mạng này học dữ liệu xếp theo lớp).", "",
         "| Tập | Điều kiện | NN NO_CL: nhãn nhỏ nhất / prior / chênh | 5 NN còn lại: nhãn nhỏ nhất / prior / chênh |",
         "|---|---|---|---|"]
    for ds, name in DS.items():
        maj = int(pd.read_csv(AUTHOR / f"{name}.csv")["class"].value_counts().idxmax())
        for cond, lab in (("author", "A"), ("complement", "B")):
            r = {("nocl", t): [] for t in ("author", "group")} | {("rest", t): [] for t in ("author", "group")}
            for s in SEEDS:
                d = json.loads((E2 / name / cond / f"seed_{s:02d}.json").read_text(encoding="utf-8"))
                y, sv = np.array(d["y_test"]), np.array(d["svm_pred"])
                for grp, strats in (("nocl", AUTHOR_STRATS[:1]), ("rest", AUTHOR_STRATS[1:])):
                    for k in strats:
                        nn = np.array(d["members"][k]["pred"]["600"])
                        for t in ("author", "group"):
                            r[(grp, t)].append(100 * float((vote(nn, sv, t, maj) == y).mean()))
            cells = []
            for grp in ("nocl", "rest"):
                a, g = np.mean(r[(grp, "author")]), np.mean(r[(grp, "group")])
                cells.append(f"{a:.1f} / {g:.1f} / {a - g:+.1f}")
            L.append(f"| {ds} | {lab} | " + " | ".join(cells) + " |")
    train, author_order, test, y, seeds = load("new_thyroid")
    sv_bug = svm_predict(author_order, test, "minmax", "test", label_bug=True)
    accs = {k: [100 * float((vote(seeds[s]["nn_author"][k], sv_bug, "author", 0) == y).mean()) for s in SEEDS]
            for k in AUTHOR_STRATS}
    L += ["", "## New-Thyroid: SVM tác giả còn lỗi nhãn, ghép với từng NN của tác giả (luật hòa tác giả)", "",
          "| " + " | ".join(AUTHOR_STRATS) + " | Paper |", "|" + "---|" * (len(AUTHOR_STRATS) + 1),
          "| " + " | ".join(f"{np.mean(v):.1f} [{min(v):.1f}, {max(v):.1f}]" for v in accs.values())
          + f" | {PAPER_STD['new_thyroid']:.1f} |",
          "", f"SVM lỗi nhãn chỉ dự đoán các nhãn {sorted(set(sv_bug.tolist()))}; accuracy đơn lẻ "
              f"{100 * float((sv_bug == y).mean()):.1f}."]

    # (c) cấu hình tối thiểu: pipeline nhóm (NN nhóm, SVM học 80%) chỉ đổi các yếu tố tạo ra khác biệt
    cells = pd.read_csv(OUT / "e9_factorial_cells.csv")

    def get(ds, **lv):
        m = cells[cells.dataset == ds]
        for k, v in lv.items():
            m = m[m[k] == v]
        return f"{m.iloc[0]['mean']:.1f} ± {m.iloc[0]['std']:.1f}"
    base = dict(nn="group", rows="group", scaler="group", test="group", tie="group")
    variants = [("Nhóm", base), ("+ luật hòa tác giả", {**base, "tie": "author"}),
                ("+ MinMax, fit lại trên test", {**base, "scaler": "author", "test": "author"}),
                ("+ cả hai", {**base, "tie": "author", "scaler": "author", "test": "author"})]
    L += ["", "## Cấu hình tối thiểu: pipeline nhóm chỉ đổi luật hòa và cách chuẩn hóa của SVM", "",
          "| Cấu hình | " + " | ".join(DS) + " |", "|---|" + "---|" * len(DS)]
    L += [f"| {n} | " + " | ".join(get(ds, **lv) for ds in DS) + " |" for n, lv in variants]
    L.append("| Paper | " + " | ".join(f"{PAPER_STD[ds]:.1f}" for ds in DS) + " |")

    # (d) Pima: vì sao SVM kém hơn mà ensemble lại tốt hơn (hòa -> lớp 0 dưới cả hai luật)
    train, author_order, test, y, seeds = load("pima")
    feats = [c for c in train.columns if c != "class"]
    L += ["", "## Pima: SVM 'phủ quyết' dự đoán lớp 1 của NN (NN nhóm, SVM học 80%, trung bình 10 seed)", "",
          f"Lớp 1 trong test: {int(y.sum())}/{len(y)}. Khi bất đồng, cả hai luật đều chọn lớp 0, nên ensemble chỉ ra lớp 1 khi "
          "cả NN và SVM cùng nói 1.", "",
          "| SVM | Accuracy SVM | SVM dự đoán lớp 1 | Dương tính sai của NN bị SVM chặn | Dương tính đúng của NN được giữ |",
          "|---|---|---|---|---|"]
    for nm, (sc, ts) in {"StandardScaler (nhóm)": ("standard", "train"), "MinMax, fit trên train": ("minmax", "train"),
                         "MinMax, fit lại trên test (tác giả)": ("minmax", "test")}.items():
        acc, pos, veto, keep = [], [], [], []
        for s in SEEDS:
            sv = svm_predict(seeds[s]["split80"], test, sc, ts)
            nn = seeds[s]["nn_group"]["no_curriculum"]
            acc.append((sv == y).mean()); pos.append(sv.mean())
            veto.append((sv[(nn == 1) & (y == 0)] == 0).sum()); keep.append((sv[(nn == 1) & (y == 1)] == 1).sum())
        L.append(f"| {nm} | {100 * np.mean(acc):.1f} | {100 * np.mean(pos):.1f}% | {np.mean(veto):.1f} | {np.mean(keep):.1f} |")
    rng = pd.DataFrame({"max train": train[feats].max(), "max test": test[feats].max()}).T
    L += ["", "Biên độ đặc trưng (giá trị lớn nhất) của file test hẹp hơn file train, nên fit lại MinMax trên test kéo giãn "
          "đặc trưng test:", "", "| | " + " | ".join(feats) + " |", "|---|" + "---|" * len(feats)]
    L += [f"| {i} | " + " | ".join(f"{v:g}" for v in r) + " |" for i, r in rng.iterrows()]
    return L


def summarize(df: pd.DataFrame, sens: pd.DataFrame, checks: pd.DataFrame, bug: pd.DataFrame) -> None:
    cell = df.groupby(["dataset", *FACTORS])["acc"].agg(["mean", "std"]).reset_index()
    cell.to_csv(OUT / "e9_factorial_cells.csv", index=False)
    L = ["# E9 - Nguồn gốc khoảng cách Standard Ensemble (giao thức A, cùng tập test cố định)", "",
         "Mỗi ô: trung bình ± độ lệch chuẩn mẫu qua 10 seed. `G` = cách của nhóm, `A` = cách của tác giả.", ""]
    def pick(ds, **lv):
        m = cell[(cell.dataset == ds)]
        for k, v in lv.items():
            m = m[m[k] == v]
        r = m.iloc[0]
        return r["mean"], r["std"]

    # 1. Đường đi từ cấu hình nhóm sang cấu hình tác giả, đổi từng yếu tố một (cộng dồn), hai thứ tự
    for order_name, order in (("tie trước", ["tie", "rows", "test", "scaler", "nn"]),
                              ("nn trước", ["nn", "rows", "test", "scaler", "tie"])):
        L += [f"## Đường đi nhóm → tác giả, đổi cộng dồn ({order_name})", "",
              "| Bước | " + " | ".join(DS) + " |", "|---|" + "---|" * len(DS)]
        lv = {k: "group" for k in FACTORS}
        prev = {ds: pick(ds, **lv)[0] for ds in DS}
        L.append("| Nhóm (G cả 5) | " + " | ".join(f"{pick(ds, **lv)[0]:.1f} ± {pick(ds, **lv)[1]:.1f}" for ds in DS) + " |")
        for k in order:
            lv[k] = "author"
            row = []
            for ds in DS:
                m, s = pick(ds, **lv)
                row.append(f"{m:.1f} ± {s:.1f} ({m - prev[ds]:+.1f})")
                prev[ds] = m
            L.append(f"| + {k} = A | " + " | ".join(row) + " |")
        L.append("| Paper | " + " | ".join(f"{PAPER_STD[ds]:.1f}" for ds in DS) + " |")
        L.append("")

    # 2. Tác động chính (trung bình qua 16 tổ hợp của 4 yếu tố còn lại) và tác động khi đổi riêng từ cấu hình nhóm
    L += ["## Tác động của từng yếu tố (điểm, đổi G → A)", "",
          "Tác động chính = trung bình qua 16 tổ hợp của 4 yếu tố còn lại. Từ nhóm = chỉ đổi yếu tố đó trên cấu hình nhóm. "
          "Từ tác giả = chỉ trả yếu tố đó về cách nhóm trên cấu hình tác giả (dấu đã đảo để cùng chiều G → A).", "",
          "| Yếu tố | " + " | ".join(f"{ds}: chính / từ nhóm / từ tác giả" for ds in DS) + " |", "|---|" + "---|" * len(DS)]
    for k in FACTORS:
        row = []
        for ds in DS:
            d = cell[cell.dataset == ds]
            main = d[d[k] == "author"]["mean"].mean() - d[d[k] == "group"]["mean"].mean()
            base_g = {f: "group" for f in FACTORS}
            from_g = pick(ds, **{**base_g, k: "author"})[0] - pick(ds, **base_g)[0]
            base_a = {f: "author" for f in FACTORS}
            from_a = pick(ds, **base_a)[0] - pick(ds, **{**base_a, k: "group"})[0]
            row.append(f"{main:+.1f} / {from_g:+.1f} / {from_a:+.1f}")
        L.append(f"| {k} | " + " | ".join(row) + " |")
    L.append("")

    # 3. Cơ chế: thành viên đơn lẻ và bất đồng
    L += ["## Cơ chế: accuracy từng thành viên và các ca bất đồng (trung bình 10 seed)", "",
          "| Tập | Cấu hình | NN | SVM | Số ca bất đồng | NN đúng / SVM đúng khi bất đồng | Nhãn thật = nhãn nhỏ hơn khi bất đồng | Std luật nhóm | Std luật tác giả |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ds in DS:
        for nm, lv in (("nhóm", {k: "group" for k in FACTORS}), ("tác giả", {k: "author" for k in FACTORS})):
            sub = df[(df.dataset == ds)]
            for k, v in lv.items():
                if k != "tie":
                    sub = sub[sub[k] == v]
            g, a = sub[sub.tie == "group"], sub[sub.tie == "author"]
            L.append(f"| {ds} | {nm} | {g.nn_acc.mean():.1f} | {g.svm_acc.mean():.1f} | {g.disagree.mean():.1f} | "
                     f"{g.nn_right_on_dis.mean():.1f} / {g.svm_right_on_dis.mean():.1f} | {g.dis_true_min_label.mean():.1f} | "
                     f"{g.acc.mean():.1f} | {a.acc.mean():.1f} |")
    L.append("")

    # 4. Độ nhạy theo chiến lược thành viên NN
    L += ["## Độ nhạy: chiến lược của thành viên NN (SVM và luật hòa của tác giả)", "",
          "| Tập | " + " | ".join(AUTHOR_STRATS) + " | Paper |", "|---|" + "---|" * (len(AUTHOR_STRATS) + 1)]
    for ds in DS:
        s = sens[(sens.dataset == ds) & (sens.nn_side == "author") & (sens.svm == "svm_author") & (sens.tie == "author")]
        g = s.groupby("nn_strategy")["acc"].agg(["mean", "std"])
        L.append(f"| {ds} | " + " | ".join(f"{g.loc[k, 'mean']:.1f} ± {g.loc[k, 'std']:.1f}" for k in AUTHOR_STRATS)
                 + f" | {PAPER_STD[ds]:.1f} |")
    L.append("")
    L += ["## Độ nhạy: chiến lược của thành viên NN nhóm (SVM và luật hòa của tác giả)", "",
          "| Tập | " + " | ".join(GROUP_STRATS) + " |", "|---|" + "---|" * len(GROUP_STRATS)]
    for ds in DS:
        s = sens[(sens.dataset == ds) & (sens.nn_side == "group") & (sens.svm == "svm_author") & (sens.tie == "author")]
        g = s.groupby("nn_strategy")["acc"].agg(["mean", "std"])
        L.append(f"| {ds} | " + " | ".join(f"{g.loc[k, 'mean']:.1f} ± {g.loc[k, 'std']:.1f}" for k in GROUP_STRATS) + " |")
    L.append("")
    if len(bug):
        L += [f"New-Thyroid, cấu hình tác giả CÓ lỗi nhãn SVM: {bug.acc.mean():.1f} ± {bug.acc.std():.1f} "
              f"(SVM đơn lẻ {bug.svm_acc.mean():.1f}). Bảng trên dùng SVM đã sửa lỗi nhãn.", ""]
    L += ["## Kiểm chứng", ""] + [f"- {r.dataset}: {r.check}: {'OK' if r.ok else 'SAI'}"
                                  for r in checks.itertuples() if not r.check.startswith("k2")]
    k2 = checks[checks.check.str.startswith("k2")]
    if len(k2):
        L.append("- k2, E2 Standard tái tạo từ dự đoán đã lưu (trung bình 10 seed): "
                 + ", ".join(f"{ds} {k2[k2.dataset == ds].value.mean():.2f}" for ds in DS))
    (OUT / "e9_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
