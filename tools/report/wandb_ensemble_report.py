"""Publish a W&B Report: test accuracy of Standard Ensemble vs DDCL Ensemble on the Table 3 datasets.

Numbers come from the ensemble runs of the W&B project (config.dataset_id, config.ensemble, config.seed,
summary.test_accuracy), 30 seeds per cell. Mean and sigma (sample std, ddof=1, as in tools/report/make_table3.py)
are in %, delta = group - paper, delta% = delta / paper. Before anything is uploaded, every cell is compared
with the table of the slides (EXPECTED below); on any mismatch the script stops.

    python tools/report/wandb_ensemble_report.py --dry-run                      # fetch, verify, print
    python tools/report/wandb_ensemble_report.py                                # create the report
    python tools/report/wandb_ensemble_report.py --update-url <report url>      # edit it in place

Needs wandb-workspaces and a recent wandb (use .venv-wandb). API key: WANDB_API_KEY, the WANDB_API_KEY= line
of .env (never printed), or a previous ``wandb login``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sync_wandb import read_env_key  # noqa: E402  (no dddcl import, see its docstring)

DATASETS = ["breast_cancer_diagnostic", "cancer", "haberman", "liver", "pima", "new_thyroid"]
LABEL = {"breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "haberman": "Haberman",
         "liver": "Liver Disorder", "pima": "Pima Diabetes", "new_thyroid": "New-Thyroid"}
ENSEMBLES = {"standard_nn_svm": "Standard Ensemble", "ddcl_6strategy": "DDCL Ensemble"}
# Paper Table 3 (Chaudhry & Sharma, Information Sciences 702, 2025): one run per cell, so sigma = 0.000.
PAPER = {
    ("breast_cancer_diagnostic", "standard_nn_svm"): 100.000, ("breast_cancer_diagnostic", "ddcl_6strategy"): 100.000,
    ("cancer", "standard_nn_svm"): 100.000, ("cancer", "ddcl_6strategy"): 100.000,
    ("haberman", "standard_nn_svm"): 90.323, ("haberman", "ddcl_6strategy"): 96.774,
    ("liver", "standard_nn_svm"): 85.294, ("liver", "ddcl_6strategy"): 97.059,
    ("pima", "standard_nn_svm"): 87.013, ("pima", "ddcl_6strategy"): 88.312,
    ("new_thyroid", "standard_nn_svm"): 95.455, ("new_thyroid", "ddcl_6strategy"): 100.000,
}
# The table on the slides (group column, delta, delta%): the numbers this report must reproduce.
EXPECTED = {
    ("breast_cancer_diagnostic", "standard_nn_svm"): ("96.55 ± 1.75", "-3.45", "-3.45%"),
    ("breast_cancer_diagnostic", "ddcl_6strategy"): ("96.32 ± 2.32", "-3.68", "-3.68%"),
    ("cancer", "standard_nn_svm"): ("96.45 ± 2.52", "-3.55", "-3.55%"),
    # Slide shows sigma 2.52 here and 4.74 for new_thyroid/standard: double rounding (2.5145 -> 2.515 -> 2.52,
    # 4.7348 -> 4.735 -> 4.74). The correctly rounded values are used, and the two slide cells should be fixed.
    ("cancer", "ddcl_6strategy"): ("96.09 ± 2.51", "-3.91", "-3.91%"),
    ("haberman", "standard_nn_svm"): ("74.73 ± 5.36", "-15.59", "-17.26%"),
    ("haberman", "ddcl_6strategy"): ("69.25 ± 6.38", "-27.53", "-28.44%"),
    ("liver", "standard_nn_svm"): ("67.43 ± 6.35", "-17.87", "-20.95%"),
    ("liver", "ddcl_6strategy"): ("68.10 ± 6.76", "-28.96", "-29.84%"),
    ("pima", "standard_nn_svm"): ("72.77 ± 4.66", "-14.24", "-16.37%"),
    ("pima", "ddcl_6strategy"): ("71.08 ± 6.43", "-17.23", "-19.51%"),
    ("new_thyroid", "standard_nn_svm"): ("94.85 ± 4.73", "-0.61", "-0.64%"),
    ("new_thyroid", "ddcl_6strategy"): ("95.76 ± 4.46", "-4.24", "-4.24%"),
}
TITLE = "Test Accuracy of Standard Ensemble and DDCL Ensemble on Benchmark Datasets"
DESCRIPTION = ("Test accuracy of the Standard Ensemble (NN + SVM) and the DDCL Ensemble (6 strategies) on the six "
               "Table 3 benchmark datasets, mean ± sigma over 30 seeds, compared with the paper. Every chart is "
               "backed by a run set listing its source runs.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def fetch_accuracy(api, path: str) -> dict:
    """{(dataset, ensemble): [test accuracy in %, ordered by seed]}; the newest run wins when a seed appears twice."""
    # The independence experiments (wandb_ensemble_independence_report.py) share dataset_id and ensemble with the official runs: exclude them.
    flt = {"$and": [{"state": "finished"}, {"config.ensemble": {"$in": list(ENSEMBLES)}},
                    {"config.data_protocol": {"$ne": "author_files"}}]}
    newest: dict = {}
    for run in api.runs(path, filters=flt, per_page=100):
        ds, en, seed = run.config.get("dataset_id"), run.config.get("ensemble"), run.config.get("seed")
        acc = run.summary.get("test_accuracy")
        if ds not in DATASETS or en not in ENSEMBLES or seed is None or acc is None:
            continue
        key = (ds, en, int(seed))
        if key not in newest or run.created_at > newest[key][0]:
            newest[key] = (run.created_at, 100.0 * float(acc))
    out: dict = {}
    for (ds, en, seed), (_, acc) in sorted(newest.items()):
        out.setdefault((ds, en), []).append(acc)
    return out


def minus(text: str) -> str:
    return text.replace("-", "−")


def build_rows(acc: dict, n_seeds: int) -> tuple[list[list[str]], list[str]]:
    """Table rows plus a list of problems (missing seeds or cells that differ from the slide table)."""
    rows, problems = [], []
    for ds in DATASETS:
        for en, en_label in ENSEMBLES.items():
            v = acc.get((ds, en), [])
            if len(v) != n_seeds:
                problems.append(f"{ds}/{en}: {len(v)} runs, expected {n_seeds}")
                continue
            m, s, paper = statistics.mean(v), statistics.stdev(v), PAPER[(ds, en)]
            d = m - paper
            cells = (f"{m:.2f} ± {s:.2f}", f"{d:+.2f}", f"{100 * d / paper:+.2f}%")
            if cells != EXPECTED[(ds, en)]:
                problems.append(f"{ds}/{en}: report {cells} != slide {EXPECTED[(ds, en)]}")
            rows.append([LABEL[ds] if en == "standard_nn_svm" else "", en_label, f"{paper:.3f} ± 0.000", *map(minus, cells)])
    return rows, problems


def md_table(rows: list[list[str]]) -> str:
    head = ["Dataset", "Ensemble", "Paper", "Ours (mean ± σ)", "Δ (points)", "Δ (%)"]
    lines = ["| " + " | ".join(head) + " |", "|---|---|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def runset_filter(dataset: str) -> str:
    names = ", ".join(f"'{e}'" for e in ENSEMBLES)
    return (f"Config('dataset_id') = '{dataset}' and Config('ensemble') in [{names}] "
            "and Config('data_protocol') != 'author_files' and State = 'finished'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--title", default=None, help="default: the built-in title; an update keeps the report's title unless given")
    ap.add_argument("--description", default=DESCRIPTION)
    ap.add_argument("--seeds", type=int, default=30, help="runs expected per (dataset, ensemble)")
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating one")
    ap.add_argument("--dry-run", action="store_true", help="fetch, verify against the slide table, print; create nothing")
    a = ap.parse_args()

    explicit_title = a.title is not None
    a.title = a.title or TITLE
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles are cp1252; the table has σ and Δ
    setup_auth()
    import wandb

    api = wandb.Api(timeout=60)
    entity = a.entity or api.default_entity
    acc = fetch_accuracy(api, f"{entity}/{a.project}")
    rows, problems = build_rows(acc, a.seeds)
    print(f"Entity: {entity}  Project: {a.project}  runs: {sum(len(v) for v in acc.values())}")
    print(md_table(rows))
    if problems:
        print("\nMISMATCH with the slide table / run counts:")
        print("\n".join("  " + p for p in problems))
        sys.exit("Aborting: nothing was uploaded.")
    print("\nAll 12 cells match the slide table.")
    if a.dry_run:
        return

    import wandb_workspaces.reports.v2 as wr

    blocks = [
        wr.H1(text=a.title),
        wr.P(text="Test accuracy of the Standard Ensemble and the DDCL Ensemble on the six benchmark datasets of "
                  "Table 3, compared with the paper (Chaudhry & Sharma, Information Sciences 702, 2025). Our numbers "
                  f"are the mean ± standard deviation of the test accuracy over {a.seeds} seeds."),
        wr.H2(text="Comparison with the paper"),
        wr.MarkdownBlock(text=md_table(rows)),
        wr.UnorderedList(items=[
            "Paper: a single run per cell, so its σ is 0.000. Ours: mean and sample standard deviation (ddof = 1) "
            f"of the test accuracy in % over {a.seeds} seeds.",
            "Δ (points) = ours − paper. Δ (%) = Δ / paper. A negative value means our ensemble scores lower than the paper.",
            "No p-value is computed because the paper's σ is 0.000.",
        ]),
        wr.H2(text="Ensembles"),
        wr.UnorderedList(items=[
            "Standard Ensemble (standard_nn_svm): one network trained without curriculum plus one SVM "
            "(C = 1, RBF kernel, gamma = scale), combined by a hard vote.",
            "DDCL Ensemble (ddcl_6strategy): six networks, one per strategy (no_curriculum, ddcl_density, "
            "ddcl_point, self_paced, sp_ddcl_density, sp_ddcl_point), combined by an equal-weight hard vote.",
            "Every member network is trained for 600 epochs. Each seed gives one ensemble run, and each ensemble "
            "run is one W&B run with config keys dataset_id, ensemble and seed.",
        ]),
        wr.H2(text="Test accuracy per dataset and source runs"),
        wr.P(text="Each chart shows the mean test accuracy (fraction, 0 to 1) of each ensemble with its standard "
                  "deviation as the range. The run table under each chart lists the source runs (click a run "
                  "name to open it); the filter used is written below the chart."),
    ]
    for ds in DATASETS:
        flt = runset_filter(ds)
        blocks.append(wr.H3(text=LABEL[ds]))
        blocks.append(wr.PanelGrid(
            runsets=[wr.Runset(entity=entity, project=a.project, name=f"{LABEL[ds]} – ensembles",
                               filters=flt, groupby=["config.ensemble"])],
            panels=[wr.BarPlot(title=f"Test accuracy on {LABEL[ds]}", metrics=["test_accuracy"],
                               groupby=wr.Config("ensemble"), groupby_aggfunc="mean", groupby_rangefunc="stddev",
                               title_x="Test accuracy", layout=wr.Layout(x=0, y=0, w=24, h=6))],
        ))
        blocks.append(wr.P(text=f"Source runs: project {a.project}, filter {flt} ({2 * a.seeds} finished runs)."))

    if a.update_url:
        report = wr.Report.from_url(a.update_url)
        report.description, report.blocks = a.description, blocks
        if explicit_title:
            report.title = a.title
        report.save()
    else:
        report = wr.Report(entity=entity, project=a.project, title=a.title, description=a.description, blocks=blocks)
        report.save()
    print("\nReport:", report.url.replace("\\", "/"))


if __name__ == "__main__":
    main()
