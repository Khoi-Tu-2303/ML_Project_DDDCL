"""E5 - Tổng hợp E2 (code tác giả, điều kiện author vs complement) + so với paper và nhóm, kiểm tra lý thuyết.

Đầu vào : outputs/ensemble_gap/e2_author_runs/<tập>/<điều kiện>/seed_*.json
          outputs/ensemble/<tập>_{ddcl_6strategy,standard_nn_svm}_s*/metrics.json (kết quả R2 600 epoch của nhóm)
Đầu ra  : outputs/ensemble_gap/
            e5_table3_comparison.csv/.md  - Paper | code tác giả (A) | code tác giả (B) | nhóm
            e5_row_type_accuracy.csv      - accuracy thành viên theo loại hàng test (đã học / validation / chưa thấy)
            e5_epoch_curve.csv            - accuracy theo epoch, tách hàng đã học và chưa thấy
            e5_theory_check.csv           - dự báo acc = f*a_seen + (1-f)*a_unseen so với quan sát
            e5_tie_rule.csv               - Standard Ensemble: luật hòa của tác giả vs của nhóm
            fig_ensemble_gap.png, fig_epoch_memorization.png
Chạy: ML_Project_DDDCL/.venv/Scripts/python.exe ML_Project_DDDCL/tools/analysis/author_code_ensemble_analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "ensemble_gap"
RUNS = G / "e2_author_runs"
GROUP = ROOT / "outputs" / "ensemble"
DS = {"Haberman": ("haberman", 90.323, 96.774), "Liver_Disorder": ("liver", 85.294, 97.059),
      "Pima_Indians_Diabetes": ("pima", 87.013, 88.312), "New-Thyroid": ("new_thyroid", 95.455, 100.000)}
STRATS = ["NO_CL", "CL_DENSITY", "CL_POINT", "SELF_PACED", "SP_DENSITY", "SP_POINT"]
CKPTS = ["25", "50", "100", "200", "300", "400", "500", "600"]


def mode_author(votes: np.ndarray) -> np.ndarray:
    """Đúng luật của ensemble_classification: DataFrame.mode(axis='columns')[0] -> nhãn NHỎ NHẤT khi hòa."""
    return pd.DataFrame(votes).mode(axis="columns")[0].to_numpy().astype(int)


def vote_prior(votes: np.ndarray, prior: dict) -> np.ndarray:
    """Luật của nhóm (D09): hòa thì chọn lớp có prior train cao hơn, rồi nhãn nhỏ hơn."""
    out = []
    for row in votes:
        u, c = np.unique(row, return_counts=True)
        cand = u[c == c.max()]
        out.append(sorted(cand, key=lambda k: (-prior.get(int(k), 0), int(k)))[0])
    return np.array(out)


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Bảng markdown đơn giản (tránh phụ thuộc tabulate)."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


AUTHOR = ROOT.parent / "DDCL" / "RealData"


def train_file(ds: str, cond: str) -> pd.DataFrame:
    return (pd.read_csv(AUTHOR / "ensemble" / f"{ds}.csv") if cond == "author"
            else pd.read_csv(next((RUNS / "_work").glob(f"{ds}_complement*/{ds}_complement.csv"))))


def svm_fixed_labels(ds: str, cond: str) -> np.ndarray:
    """SVM của tác giả nhưng KHÔNG chuẩn hoá cột nhãn (lỗi gốc: MinMax cả cột 'class' rồi ép int8, làm 3 lớp
    {0,1,2} -> {0,0,1}). Giữ nguyên mọi điểm còn lại: MinMax fit trên train, test được fit_transform lại trên chính
    test (như code gốc), SVC() mặc định. SVM tất định nên chỉ phụ thuộc file train."""
    from sklearn import preprocessing, svm
    test = pd.read_csv(AUTHOR / "ensemble" / f"{ds}_test.csv")
    train = train_file(ds, cond)
    Xtr = preprocessing.MinMaxScaler().fit_transform(train.drop(columns="class").values)
    Xte = preprocessing.MinMaxScaler().fit_transform(test.drop(columns="class").values)
    multi = train["class"].nunique() > 2
    model = svm.SVC(cache_size=1000, decision_function_shape="ovo") if multi else svm.SVC(cache_size=1000)
    return model.fit(Xtr, train["class"].values).predict(Xte).astype(int)


def load(ds: str, cond: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RUNS / ds / cond).glob("seed_*.json"))]


def group_results(gid: str, ens: str) -> np.ndarray:
    vals = [json.loads(p.read_text(encoding="utf-8"))["metrics"]["accuracy"]
            for p in GROUP.glob(f"{gid}_{ens}_s*/metrics.json")]
    return np.array(vals) * 100


def main() -> None:
    comp_rows, rowtype_rows, curve_rows, theory_rows, tie_rows = [], [], [], [], []
    for ds, (gid, p_std, p_ddcl) in DS.items():
        for cond in ("author", "complement"):
            recs = load(ds, cond)
            if not recs:
                continue
            ddcl, ddcl200, std_a, std_g, svm_acc, mem_acc = [], [], [], [], [], []
            std_fix, svm_fix_acc = [], []
            svm_fix = svm_fixed_labels(ds, cond)
            train_prior = {int(k): int(v) for k, v in train_file(ds, cond)["class"].value_counts().items()}
            for r in recs:
                y = np.array(r["y_test"])
                in_file = np.array(r["test_in_train_file"])
                votes = np.stack([r["members"][s]["pred"]["600"] for s in STRATS], axis=1)
                votes200 = np.stack([r["members"][s]["pred"]["200"] for s in STRATS], axis=1)
                ddcl.append((mode_author(votes) == y).mean())
                ddcl200.append((mode_author(votes200) == y).mean())
                svm = np.array(r["svm_pred"])
                svm_acc.append((svm == y).mean())
                nn = np.array(r["members"]["NO_CL"]["pred"]["600"])
                sv = np.stack([nn, svm], axis=1)
                std_a.append((mode_author(sv) == y).mean())
                prior = train_prior   # phân bố lớp của file train (luật D09 của nhóm)
                std_g.append((vote_prior(sv, prior) == y).mean())
                svm_fix_acc.append((svm_fix == y).mean())
                std_fix.append((mode_author(np.stack([nn, svm_fix], axis=1)) == y).mean())
                dis = (nn != svm)
                tie_rows.append({"dataset": ds, "condition": cond, "seed": r["seed"],
                                 "disagree_rate": dis.mean(),
                                 "std_author_tie": std_a[-1], "std_prior_tie": std_g[-1],
                                 "y_on_disagreement_is_min_label": float((y[dis] == y.min()).mean()) if dis.any() else np.nan})
                for s in STRATS:
                    m = r["members"][s]
                    trained = np.array(m["test_in_training_df"])
                    valrow = np.array(m["test_in_validation_df"]) & ~trained
                    unseen = ~in_file
                    pred = np.array(m["pred"]["600"])
                    ok = pred == y
                    mem_acc.append(ok.mean())
                    rowtype_rows.append({
                        "dataset": ds, "condition": cond, "seed": r["seed"], "strategy": s,
                        "frac_trained": trained.mean(), "frac_val_only": valrow.mean(), "frac_unseen": unseen.mean(),
                        "acc_all": ok.mean(),
                        "acc_trained": ok[trained].mean() if trained.any() else np.nan,
                        "acc_val_only": ok[valrow].mean() if valrow.any() else np.nan,
                        "acc_unseen": ok[unseen].mean() if unseen.any() else np.nan,
                        "final_train_acc_keras": m["final_train_acc"],
                    })
                    for ck in CKPTS:
                        okc = np.array(m["pred"][ck]) == y
                        curve_rows.append({"dataset": ds, "condition": cond, "seed": r["seed"], "strategy": s,
                                           "epoch": int(ck), "acc_all": okc.mean(),
                                           "acc_trained": okc[trained].mean() if trained.any() else np.nan,
                                           "acc_not_trained": okc[~trained].mean() if (~trained).any() else np.nan})
            ddcl, std_a, std_g = (np.array(v) * 100 for v in (ddcl, std_a, std_g))
            comp_rows.append({
                "dataset": ds, "source": f"author_code_{cond}", "n_seeds": len(recs),
                "ddcl_mean": ddcl.mean(), "ddcl_sd": ddcl.std(ddof=0), "ddcl_min": ddcl.min(), "ddcl_max": ddcl.max(),
                "std_mean": std_a.mean(), "std_sd": std_a.std(ddof=0), "std_min": std_a.min(), "std_max": std_a.max(),
                "std_prior_tie_mean": std_g.mean(),
                "std_svm_label_fixed_mean": np.mean(std_fix) * 100, "std_svm_label_fixed_sd": np.std(std_fix) * 100,
                "svm_label_fixed_acc": np.mean(svm_fix_acc) * 100,
                "ddcl_at_200ep_mean": np.mean(ddcl200) * 100,
                "member_mean": np.mean(mem_acc) * 100, "svm_mean": np.mean(svm_acc) * 100,
                "P_single_draw_ddcl_ge_paper": float(np.mean(ddcl >= p_ddcl - 1e-3)),
                "P_single_draw_std_ge_paper": float(np.mean(std_a >= p_std - 1e-3)),
                "P_ddcl_ge_std": float(np.mean(ddcl >= std_a)),
            })
        gd, gs = group_results(gid, "ddcl_6strategy"), group_results(gid, "standard_nn_svm")
        comp_rows.append({"dataset": ds, "source": "group_pipeline", "n_seeds": len(gd),
                          "ddcl_mean": gd.mean(), "ddcl_sd": gd.std(ddof=0), "ddcl_min": gd.min(), "ddcl_max": gd.max(),
                          "std_mean": gs.mean(), "std_sd": gs.std(ddof=0), "std_min": gs.min(), "std_max": gs.max(),
                          "P_single_draw_ddcl_ge_paper": float(np.mean(gd >= p_ddcl - 1e-3)),
                          "P_single_draw_std_ge_paper": float(np.mean(gs >= p_std - 1e-3)),
                          "P_ddcl_ge_std": float(np.mean(gd >= gs))})
        comp_rows.append({"dataset": ds, "source": "paper", "n_seeds": 1, "ddcl_mean": p_ddcl, "ddcl_sd": 0.0,
                          "std_mean": p_std, "std_sd": 0.0})

    comp = pd.DataFrame(comp_rows)
    comp.to_csv(G / "e5_table3_comparison.csv", index=False)
    rt = pd.DataFrame(rowtype_rows)
    rt.to_csv(G / "e5_row_type_accuracy.csv", index=False)
    cv = pd.DataFrame(curve_rows)
    cv.to_csv(G / "e5_epoch_curve.csv", index=False)
    pd.DataFrame(tie_rows).to_csv(G / "e5_tie_rule.csv", index=False)

    # Lý thuyết: acc_member ~ f_trained * a_trained + (1 - f_trained) * a_not_trained (kiểm tra phân rã),
    # và dự báo chéo: dùng a_trained từ điều kiện author và a_unseen từ điều kiện complement.
    for ds in DS:
        a = rt[(rt.dataset == ds) & (rt.condition == "author")]
        b = rt[(rt.dataset == ds) & (rt.condition == "complement")]
        if a.empty or b.empty:
            continue
        f = a.frac_trained.mean()
        a_tr = a.acc_trained.mean()
        a_gen = b.acc_all.mean()            # khả năng tổng quát hoá thật: cùng tập test, train tách đúng
        theory_rows.append({"dataset": ds, "f_trained_per_member": f, "acc_on_trained_rows_A": a_tr,
                            "acc_generalisation_B": a_gen,
                            "predicted_member_acc_A": f * a_tr + (1 - f) * a_gen,
                            "observed_member_acc_A": a.acc_all.mean(),
                            "acc_unseen_rows_A": a.acc_unseen.mean()})
    th = pd.DataFrame(theory_rows)
    th.to_csv(G / "e5_theory_check.csv", index=False)

    # Bảng markdown
    lines = ["# E5 - Table 3: paper vs code tác giả (A: file tác giả, B: phần bù đúng) vs nhóm", "",
             "| Tập | Nguồn | n | DDCL Ens. (TB ± sd) [min-max] | Std Ens. (TB ± sd) [min-max] | Std, SVM sửa nhãn | "
             "Std, hòa theo prior | P(1 lần >= paper DDCL) | P(DDCL >= Std) |",
             "|---|---|---|---|---|---|---|---|---|"]
    def opt(v):
        return "" if v is None or pd.isna(v) else f"{v:.2f}"

    for _, r in comp.iterrows():
        rng = lambda lo, hi: "" if pd.isna(lo) else f" [{lo:.1f}-{hi:.1f}]"  # noqa: E731
        p1 = "" if pd.isna(r.get("P_single_draw_ddcl_ge_paper")) else f"{r['P_single_draw_ddcl_ge_paper']:.2f}"
        p2 = "" if pd.isna(r.get("P_ddcl_ge_std")) else f"{r['P_ddcl_ge_std']:.2f}"
        lines.append(f"| {r['dataset']} | {r['source']} | {int(r['n_seeds'])} | {r['ddcl_mean']:.2f} ± {r['ddcl_sd']:.2f}"
                     f"{rng(r.get('ddcl_min'), r.get('ddcl_max'))} | {r['std_mean']:.2f} ± {r['std_sd']:.2f}"
                     f"{rng(r.get('std_min'), r.get('std_max'))} | {opt(r.get('std_svm_label_fixed_mean'))} | "
                     f"{opt(r.get('std_prior_tie_mean'))} | {p1} | {p2} |")
    lines += ["", "## Accuracy thành viên theo loại hàng test (code tác giả, 600 epoch, TB qua seed và 6 chiến lược)", "",
              md(rt.groupby(["dataset", "condition"])[["frac_trained", "frac_val_only", "frac_unseen", "acc_all",
                                                       "acc_trained", "acc_val_only", "acc_unseen",
                                                       "final_train_acc_keras"]].mean()),
              "", "## Kiểm tra lý thuyết", "", md(th, index=False)]
    (G / "e5_table3_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(comp, cv)


def plot(comp: pd.DataFrame, cv: pd.DataFrame) -> None:
    order = ["paper", "author_code_author", "author_code_complement", "group_pipeline"]
    labels = {"paper": "Paper (1 lần)", "author_code_author": "Code tác giả + file tác giả (A)",
              "author_code_complement": "Code tác giả + tách đúng (B)", "group_pipeline": "Pipeline nhóm"}
    colors = {"paper": "#7f7f7f", "author_code_author": "#d62728", "author_code_complement": "#1f77b4",
              "group_pipeline": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    dss = list(DS)
    w = 0.2
    for ax, col, title in zip(axes, ["ddcl", "std"], ["DDCL Ensemble", "Standard Ensemble (NN + SVM)"]):
        for j, src in enumerate(order):
            sub = comp[comp.source == src].set_index("dataset").reindex(dss)
            x = np.arange(len(dss)) + (j - 1.5) * w
            ax.bar(x, sub[f"{col}_mean"], w, yerr=sub[f"{col}_sd"], color=colors[src], label=labels[src], capsize=2)
        ax.set_xticks(np.arange(len(dss)), [d.replace("_", " ") for d in dss], fontsize=9)
        ax.set_ylim(40, 102)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Accuracy test (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(G / "fig_ensemble_gap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(DS), figsize=(15, 3.6), sharey=True)
    for ax, ds in zip(axes, DS):
        for cond, ls in (("author", "-"), ("complement", "--")):
            sub = cv[(cv.dataset == ds) & (cv.condition == cond)].groupby("epoch")[["acc_trained", "acc_not_trained", "acc_all"]].mean()
            if sub.empty:
                continue
            if cond == "author":
                ax.plot(sub.index, sub.acc_trained * 100, ls, color="#d62728", label="A: hàng test mạng đã học")
                ax.plot(sub.index, sub.acc_not_trained * 100, ls, color="#ff9896", label="A: hàng test chưa học (val + ngoài file)")
            ax.plot(sub.index, sub.acc_all * 100, ls, color="#1f77b4" if cond == "complement" else "#8c564b",
                    label=("A" if cond == "author" else "B") + ": toàn tập test")
        ax.axvline(200, color="gray", lw=.8, ls=":")
        ax.set_title(ds.replace("_", " "), fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Accuracy (%) - TB 6 chiến lược")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(G / "fig_epoch_memorization.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
