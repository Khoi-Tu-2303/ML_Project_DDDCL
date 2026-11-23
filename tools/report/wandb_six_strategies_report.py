"""Build the R1 comparison table (Paper vs group) from the W&B runs and publish it as a W&B Report.

Steps: (1) read finished runs of the project through the W&B API (config.dataset_id, config.strategy,
summary.test_accuracy); (2) aggregate per (dataset, strategy): mean and population sigma (ddof=0, as in
doc 19); (3) merge the paper's mean (outputs/gap_analysis/three_way.csv) and sigma (typed from Tables 1 and 2);
(4) compute delta, relative delta and the Welch t-test p (same formula as tools/analysis/paper_vs_group_table.py);
(5) log the result as a wandb.Table and embed it in a Report.

    python tools/report/wandb_six_strategies_report.py --project dynamic-ddcl --datasets breast_cancer_diagnostic cancer
    python tools/report/wandb_six_strategies_report.py --project dynamic-ddcl --dry-run      # print only, no upload

The report step needs ``pip install wandb-workspaces``; without it the table is still logged and
the script tells you how to add it to a report by hand. API key: ``wandb login`` or WANDB_API_KEY.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
NAME = dict(zip(ORDER, ["No Curriculum", "DDCL-Density", "DDCL-Point", "Self-Paced", "SP DDCL-Density", "SP DDCL-Point"]))
# Paper sigma (Table 1 / Table 2 of dynamic-ddcl.pdf), same order as ORDER; copied from paper_vs_group_table.py.
PSD = {
    "haberman": [8.898, 10.353, 9.424, 8.785, 10.741, 10.054],
    "new_thyroid": [5.280, 5.409, 5.683, 4.488, 4.882, 6.609],
    "banknote": [0.309, 0.261, 0.217, 0.227, 0.296, 0.371],
    "breast_cancer_diagnostic": [2.442, 2.673, 2.953, 2.185, 3.062, 2.293],
    "cancer": [3.993, 2.658, 3.100, 3.789, 2.999, 2.526],
    "liver": [6.477, 9.052, 6.098, 8.347, 9.237, 8.337],
    "pima": [6.658, 5.933, 5.460, 5.131, 6.468, 5.967],
    "isolet": [0.464, 0.872, 0.495, 0.654, 0.738, 0.752],
    "optical_digits": [0.790, 0.703, 0.696, 0.701, 0.711, 0.822],
    "clean1": [4.359, 5.489, 5.063, 3.946, 4.160, 3.077],
}
LABEL = {
    "haberman": "Haberman's Survival", "new_thyroid": "New-Thyroid", "banknote": "Banknote",
    "breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "liver": "Liver Disorder",
    "pima": "Pima Indians Diabetes", "isolet": "ISOLET", "optical_digits": "Optical Digits", "clean1": "Clean1",
}


def load_paper() -> pd.Series:
    """Paper mean (%) per (dataset, strategy) for all 10 datasets (outputs/r1_summary.csv only has 3 of them)."""
    t = pd.read_csv(ROOT / "outputs" / "gap_analysis" / "three_way.csv")
    return t.set_index(["ds", "strat"])["paper"]


def fetch_runs(entity: str | None, project: str) -> pd.DataFrame:
    """One row per (dataset, strategy, seed): test accuracy in % taken from the W&B run summary."""
    import wandb

    api = wandb.Api(timeout=60)
    path = f"{entity or api.default_entity}/{project}"
    rows = []
    for run in api.runs(path, filters={"state": "finished"}):
        ds, st = run.config.get("dataset_id"), run.config.get("strategy")
        acc = run.summary.get("test_accuracy")
        if ds is None or st is None or acc is None:
            continue
        rows.append({"dataset_id": ds, "strategy": st, "seed": run.config.get("seed"),
                     "acc": 100 * float(acc), "created": run.created_at, "run_url": run.url})
    df = pd.DataFrame(rows)
    # A resumed/re-run seed can appear twice: keep the newest run per (dataset, strategy, seed).
    return df.sort_values("created").drop_duplicates(["dataset_id", "strategy", "seed"], keep="last")


def welch(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> tuple[float, float, float]:
    """Welch t-test from summary statistics: (t, df, two-sided p)."""
    v1, v2 = s1**2 / n1, s2**2 / n2
    t = (m1 - m2) / np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    return t, df, 2 * stats.t.sf(abs(t), df)


def build_rows(df: pd.DataFrame, datasets: list[str], n_paper: int = 30) -> list[list]:
    paper = load_paper()
    out = []
    for ds in datasets:
        for i, st in enumerate(ORDER):
            g = df[(df.dataset_id == ds) & (df.strategy == st)]["acc"]
            if len(g) < 2:
                print(f"[skip] {ds}/{st}: {len(g)} finished run(s)")
                continue
            m, s, n = g.mean(), g.std(ddof=0), len(g)
            pm, ps = float(paper[(ds, st)]), PSD[ds][i]
            d = m - pm
            _, _, p = welch(m, s, n, pm, ps, n_paper)
            out.append([LABEL[ds], NAME[st], f"{pm:.3f} ± {ps:.3f}", f"{m:.2f} ± {s:.2f}",
                        round(d, 2), round(100 * d / pm, 2), round(float(p), 3), n])
    return out


# One fixed colour per strategy, defined once for every dataset: grey = baselines, blue = DDCL, orange = SP DDCL
# (dark = Density, light = Point). Blue/orange stay distinguishable for red-green colour blindness.
COLOR = {"no_curriculum": "#4B5563", "self_paced": "#9CA3AF", "ddcl_density": "#1D4ED8",
         "ddcl_point": "#60A5FA", "sp_ddcl_density": "#C2410C", "sp_ddcl_point": "#FB923C"}


def make_figure(df: pd.DataFrame, datasets: list[str], out_png: Path):
    """Small multiples, one panel per dataset: mean +/- sigma (ddof=0) of the group, diamond = paper mean."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper = load_paper()
    ncols = min(2, len(datasets))
    nrows = -(-len(datasets) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.0 * nrows), squeeze=False, constrained_layout=True)
    for ax, ds in zip(axes.ravel(), datasets):
        ys = np.arange(len(ORDER))[::-1]
        lo, hi = [], []
        for y, st in zip(ys, ORDER):
            g = df[(df.dataset_id == ds) & (df.strategy == st)]["acc"]
            if g.empty:
                continue
            m, s = g.mean(), g.std(ddof=0)
            ax.barh(y, m, xerr=s, color=COLOR[st], height=0.62, error_kw={"ecolor": "#111827", "capsize": 3, "lw": 1})
            ax.plot(paper[(ds, st)], y, "D", color="white", mec="#111827", ms=6, zorder=3)
            lo.append(min(m - s, paper[(ds, st)])); hi.append(max(m + s, paper[(ds, st)]))
        ax.set_yticks(ys, [NAME[s] for s in ORDER])
        ax.set_title(f"{LABEL[ds]} (n = {int(df[df.dataset_id == ds].groupby('strategy').size().max())} seed)", fontsize=10)
        if lo:
            pad = 0.03 * (max(hi) - min(lo))
            ax.set_xlim(min(lo) - pad, min(100.0, max(hi) + pad))
        ax.set_xlabel("test accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis("off")
    fig.suptitle("Nhóm: TB ± σ (ddof=0)   ◇ = TB của paper", fontsize=9, color="#4B5563")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: your account)")
    ap.add_argument("--datasets", nargs="+", default=["breast_cancer_diagnostic", "cancer"], choices=list(PSD))
    ap.add_argument("--title", default="R1: so sánh kết quả của nhóm với paper")
    ap.add_argument("--dry-run", action="store_true", help="print the table, upload nothing")
    a = ap.parse_args()

    df = fetch_runs(a.entity, a.project)
    df = df[df.dataset_id.isin(a.datasets)]
    rows = build_rows(df, a.datasets)
    cols = ["Tập", "Chiến lược", "Paper (TB ± σ)", "Nhóm (TB ± σ)", "Δ (điểm)", "Δ (%)", "p (Welch)", "n"]
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))
    png = ROOT / "outputs" / "r1_wandb_chart.png"
    fig = make_figure(df, a.datasets, png) if rows else None
    print("Chart saved:", png)
    if a.dry_run or not rows:
        return

    import subprocess

    import wandb

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""
    # Provenance: stored in the config of the run that produced the table (visible on that run's page).
    prov = {
        "script": "tools/report/wandb_six_strategies_report.py", "git_commit": commit or "unknown",
        "source_project": a.project, "source_filter": "state=finished; config.dataset_id/strategy; summary.test_accuracy x100",
        "datasets": a.datasets, "sigma": "population (ddof=0)", "test": "Welch two-sided, n_group=#runs, n_paper=30",
        "paper_mean": "outputs/gap_analysis/three_way.csv (paper)", "paper_sigma": "dynamic-ddcl.pdf Table 1 (p.8) / Table 2 (p.9)",
    }
    # Raw rows: one line per source run, with a link, so every table cell can be traced to its runs.
    src_cols = ["Tập", "Chiến lược", "seed", "test_accuracy (%)", "run"]
    src = [[LABEL[r.dataset_id], NAME[r.strategy], r.seed, round(r.acc, 3), r.run_url]
           for r in df.sort_values(["dataset_id", "strategy", "seed"]).itertuples()]

    with wandb.init(entity=a.entity, project=a.project, job_type="report-table", name="r1-comparison-table", config=prov) as run:
        run.log({"r1_comparison_table": wandb.Table(columns=cols, data=rows),
                 "r1_source_runs": wandb.Table(columns=src_cols, data=src),
                 "r1_chart": wandb.Image(fig)})
        entity = run.entity

    try:
        import wandb_workspaces.reports.v2 as wr
    except ImportError:
        print("\nTable logged as 'r1_comparison_table'. For the report: pip install wandb-workspaces and rerun, "
              "or in the report UI type '/' -> Weave -> Summary table -> pick run 'r1-comparison-table'.")
        return
    report = wr.Report(
        entity=entity, project=a.project, title=a.title,
        blocks=[
            wr.H1(text=a.title),
            wr.P(text="Δ = Nhóm − Paper (điểm %). σ là độ lệch chuẩn tổng thể (ddof=0). "
                      "p: Welch t-test hai phía từ (TB, σ, n)."),
            wr.WeaveBlockSummaryTable(entity=entity, project=a.project, table_name="r1_comparison_table"),
            wr.H2(text="Nguồn số liệu"),
            wr.P(text="Cột Nhóm: trung bình và σ (ddof=0) của test accuracy (%) trên n run đã hoàn thành của project "
                      f"{a.project}, lọc theo config.dataset_id và config.strategy. Cột Paper: Table 1 (trang 8) và "
                      "Table 2 (trang 9) của Chaudhry & Sharma (2025). Cấu hình, commit và script tạo bảng nằm trong "
                      "config của run r1-comparison-table; từng run nguồn (kèm link) ở bảng bên dưới."),
            wr.WeaveBlockSummaryTable(entity=entity, project=a.project, table_name="r1_source_runs"),
        ],
    )
    report.save()
    print("\nReport:", report.url)


if __name__ == "__main__":
    main()
