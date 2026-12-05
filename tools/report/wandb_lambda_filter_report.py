"""Publish the W&B Report of the batch-level filtering experiment: noise selectivity of self-paced learning.

Selectivity, sigma_r and its ceiling are computed offline from filter.json (they are not logged during training),
so this script first writes them into the uploaded runs:

    config.lf_arm            self_paced | sp_ddcl_density | sp_ddcl_point | oracle
    config.lf_noise_rate     0, 10, 20 or 30 (percent)
    summary.lf_sigma_r       standard deviation of the noise ratio over the batches
    summary.lf_selectivity   share of noisy samples rejected minus share of clean samples rejected (noise > 0)
    summary.lf_bound         ceiling of the selectivity from sigma_r and the measured rejection rate (noise > 0)

Source runs (upload them first with tools/wandb/sync_wandb.py) written by tools/experiment/lambda_filter_run.py.
The numbers come from tools/analysis/lambda_filter_bound.py.

    python tools/report/wandb_lambda_filter_report.py --annotate              # write the values into the runs
    python tools/report/wandb_lambda_filter_report.py                         # create the report
    python tools/report/wandb_lambda_filter_report.py --update-url <url>      # edit it in place

Run from the repository root. Needs wandb-workspaces (use .venv-wandb). API key: WANDB_API_KEY, .env (never
printed) or ``wandb login``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "wandb"))
from sync_wandb import read_env_key  # noqa: E402

RUNS_CSV = ROOT / "outputs" / "lambda_filter" / "bound_runs.csv"
TABLE_CSV = ROOT / "outputs" / "lambda_filter" / "bound_table.csv"
DATASETS = {"cancer": "Cancer", "banknote": "Banknote", "pima": "Pima", "haberman": "Haberman", "liver": "Liver"}
# config.lf_arm -> (line name, colour)
ARMS = {"self_paced": ("Random order", "#191919"), "sp_ddcl_density": ("SP-DDCL Density", "#f47230"),
        "sp_ddcl_point": ("SP-DDCL Point", "#257de0"), "oracle": ("Oracle (noisy samples last)", "#00b894")}
TITLE = "Batch-Level Self-Paced Filtering Limits Noise Selectivity"
DESCRIPTION = ("Self-paced learning keeps or rejects whole batches, so its ability to reject noisy labels is capped "
               "by how unevenly the curriculum spreads those labels over the batches.")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def annotate(api, entity: str, project: str, workers: int) -> None:
    """Write the offline values of every run into its W&B config and summary."""
    rows = read_rows(RUNS_CSV)

    def one(row: dict) -> str | None:
        run_id = Path(row["run_dir"]).name
        values = {"lf_sigma_r": row["sigma_r"], "lf_selectivity": row["selectivity"], "lf_bound": row["bound_tight"]}
        values = {k: float(v) for k, v in values.items() if v and not math.isnan(float(v))}
        for attempt in range(5):
            try:
                run = api.run(f"{entity}/{project}/{run_id}")
                rate = round(float(row["rate"]) * 100)
                if run.config.get("lf_arm") == row["arm"] and all(k in run.summary.keys() for k in values):
                    return None
                run.config["lf_arm"], run.config["lf_noise_rate"] = row["arm"], rate
                for key, value in values.items():
                    run.summary[key] = value
                run.update()
                return None
            except Exception as exc:
                if attempt == 4:
                    return f"{run_id}: {type(exc).__name__}: {exc}"
                time.sleep(3.0 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        problems = [p for p in pool.map(one, rows) if p]
    print(f"Annotated {len(rows) - len(problems)} / {len(rows)} runs")
    for line in problems[:10]:
        print("  ", line)


def markdown_table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])


def result_tables() -> tuple[str, str]:
    """Markdown tables: ceiling and selectivity at 20% noise, selectivity at every noise level."""
    cells = {(round(float(r["rate"]) * 100), r["dataset"], r["arm"]): r for r in read_rows(TABLE_CSV)}

    def value(rate, dataset, arm, key):
        return f"{float(cells[(rate, dataset, arm)][key]):.2f}"

    main = markdown_table(
        ["Dataset", "sigma_r random", "sigma_r Density", "sigma_r Point", "Ceiling Density", "Ceiling Point",
         "S random", "S Density", "S Point", "S oracle"],
        [[label]
         + [f"{float(cells[(20, d, a)]['sigma_r']):.3f}" for a in ("self_paced", "sp_ddcl_density", "sp_ddcl_point")]
         + [value(20, d, a, "bound_tight") for a in ("sp_ddcl_density", "sp_ddcl_point")]
         + [value(20, d, a, "selectivity") for a in ARMS]
         for d, label in DATASETS.items()])
    by_rate = markdown_table(
        ["Dataset", "Order", "Noise 10%", "Noise 20%", "Noise 30%"],
        [[label, name] + [value(rate, d, a, "selectivity") for rate in (10, 20, 30)]
         for d, label in DATASETS.items() for a, (name, _) in ARMS.items()])
    return main, by_rate


def build_blocks(wr, entity: str, project: str) -> list:
    """All blocks of the report."""
    main, by_rate = result_tables()
    blocks = [
        wr.H1(text=TITLE),
        wr.H2(text="The ceiling"),
        wr.P(text="Self-paced learning rejects a batch when its mean loss reaches the threshold lambda, so all samples "
                  "of a batch share one decision. Take a random training sample: r is the noise ratio of its batch, "
                  "A = 1 if that batch is rejected, rho = E[r] and q = P(A = 1). The selectivity "
                  "S = P(rejected | noisy) - P(rejected | clean) then satisfies"),
        wr.LatexBlock(text=r"S=\frac{\mathrm{Cov}(A,r)}{\rho(1-\rho)},\qquad "
                           r"|S|\le\frac{\sigma_r\sqrt{q(1-q)}}{\rho(1-\rho)}\le\frac{\sigma_r}{2\rho(1-\rho)}"),
        wr.P(text="For a fixed split into batches this holds for every lambda, model and epoch. When noisy labels are "
                  "spread at random, sigma_r is about sqrt(rho (1 - rho) / m); with batch size m = 32 and rho = 0.2 "
                  "the loose ceiling is about 0.22. A high ceiling is necessary, not sufficient: the loss must also "
                  "separate noisy from clean samples around lambda."),
        wr.H2(text="Settings"),
        wr.UnorderedList(items=[
            "Symmetric label noise (NCAR) of 0, 10, 20 and 30% in the training split; validation and test stay clean.",
            "Five binary datasets, 30 seeds per order, dataset and noise level (2,250 runs).",
            "Self-paced learning as the authors intended it: 10 warm-up epochs, lambda from 0.4 to 0.6 (growth 1.1).",
            "The authors' network architecture for each dataset, 200 epochs, batch size 32, Adam (learning rate "
            "0.001, eps 1e-7), stratified 70/20/10 split, SMOTE off.",
            "Oracle: the SP-DDCL Point order with every flipped sample moved to the end. It needs the true labels and "
            "is only a diagnostic.",
            "S and the ceiling are computed at the epochs that score every batch, then averaged.",
        ]),
        wr.H2(text="Noise level 20%: ceiling and measured selectivity (mean over 30 seeds)"),
        wr.MarkdownBlock(text=main),
    ]
    for dataset, label in DATASETS.items():
        runsets = [wr.Runset(entity=entity, project=project, name=name, groupby=["config.lf_arm"],
                             filters=f"Config('dataset_id') = '{dataset}' and Config('lf_arm') = '{arm}' "
                                     "and Config('lf_noise_rate') = 20")
                   for arm, (name, _) in ARMS.items()]
        colors = {wr.RunsetGroup(runset_name=name, keys=(wr.RunsetGroupKey(key=wr.Config("lf_arm"), value=arm),)): color
                  for arm, (name, color) in ARMS.items()}
        panels = [wr.BarPlot(title=f"{label}: {title}", metrics=[wr.SummaryMetric(key)], orientation="h",
                             groupby_aggfunc="mean", layout=wr.Layout(x=8 * i, y=0, w=8, h=7))
                  for i, (key, title) in enumerate((("lf_sigma_r", "sigma_r"), ("lf_bound", "ceiling of S"),
                                                    ("lf_selectivity", "selectivity S")))]
        blocks += [wr.H3(text=label), wr.PanelGrid(runsets=runsets, panels=panels, custom_run_colors=colors)]
    blocks += [
        wr.H2(text="Selectivity at every noise level"),
        wr.MarkdownBlock(text=by_rate),
        wr.H2(text="Findings"),
        wr.UnorderedList(items=[
            "With a random order the filter is close to blind (S at most 0.11 at 20% noise).",
            "DDCL concentrates the noise only on some datasets: Cancer reaches S of about 0.49, Liver is no better "
            "than random.",
            "Moving all noisy samples to the end raises S strongly on four datasets, but Liver stays near zero: "
            "concentrating the noise is not enough on its own.",
        ]),
        wr.H2(text="Scope"),
        wr.UnorderedList(items=[
            "NCAR noise, five binary datasets, SMOTE off, self-paced learning as intended by the authors.",
            "This is a limitation of noise filtering; it does not show that accuracy drops in general.",
            "Per-sample selection (for example a loss quantile inside each class) would not be bound by sigma_r; it "
            "has not been tested.",
        ]),
    ]
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--annotate", action="store_true", help="write sigma_r, ceiling and selectivity into the runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating one")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    os.environ.setdefault("WANDB_REPORT_API_ENABLE_V2", "True")
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key
    import wandb

    api = wandb.Api(timeout=60)
    entity = a.entity or api.default_entity
    if a.annotate:
        annotate(api, entity, a.project, a.workers)
        return

    import wandb_workspaces.reports.v2 as wr

    blocks = build_blocks(wr, entity, a.project)
    if a.update_url:
        # the part after "--" identifies the report
        report = wr.Report.from_url(a.update_url.replace("?--", "--"))
        report.description, report.blocks = DESCRIPTION, blocks
    else:
        report = wr.Report(entity=entity, project=a.project, title=TITLE, description=DESCRIPTION, blocks=blocks)
    report.save()
    url = report.url.replace("\\", "/")
    print("Report:", url)

    # đọc lại report vừa lưu để chắc rằng đủ run set, panel và màu
    saved = wr.Report.from_url(url.replace("?--", "--"))
    for grid in (b for b in saved.blocks if isinstance(b, wr.PanelGrid)):
        print([r.name for r in grid.runsets], [p.title for p in grid.panels], len(grid.custom_run_colors))
        print("  ", grid.runsets[0].filters, grid.runsets[0].groupby)


if __name__ == "__main__":
    main()
