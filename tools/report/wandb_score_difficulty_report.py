"""Publish the W&B Report of experiment E2: DDCL difficulty scores against held-out difficulty on real data.

Source runs (upload them first with tools/wandb/sync_wandb.py):
    e2_score_difficulty_<dataset>                      one run per dataset, written by
                                                       tools/analysis/score_vs_heldout_difficulty.py
    <dataset>_no_curriculum_s<seed>_geometry_score     the No Curriculum networks that define the difficulty

The report shows the Spearman correlation of DDCL Point and DDCL Density only. The tables are read from
outputs/score_vs_difficulty_heldout/*.csv. The numbers of the combined chart (all datasets,
bootstrap 95% intervals) are logged as a table to one summary run (experiment score_spearman_summary); the report draws
that table with a W&B custom chart (Vega-Lite preset ``<entity>/ddcl_spearman_ci``, created by this script). After the
report is saved its link replaces the placeholder in README.md (experiment E2).

    python tools/report/wandb_score_difficulty_report.py --print-tables          # local only, no W&B
    python tools/report/wandb_score_difficulty_report.py                         # create the report
    python tools/report/wandb_score_difficulty_report.py --update-url <url>      # edit it in place

Run from the repository root. Needs wandb-workspaces (use .venv-wandb). API key: WANDB_API_KEY, .env (never
printed) or ``wandb login``.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "wandb"))
sys.path.insert(0, str(ROOT / "tools"))

RESULTS = ROOT / "outputs" / "score_vs_difficulty_heldout"
README = ROOT / "README.md"
PLACEHOLDER = "(link Report E2: điền sau khi tạo)"
SEEDS = range(30)
INCLUDED = ["banknote", "breast_cancer_diagnostic", "cancer", "clean1", "new_thyroid"]
EXCLUDED = ["haberman", "liver", "pima"]
LABEL = {"banknote": "Banknote", "breast_cancer_diagnostic": "Breast Cancer Diagnostic", "cancer": "Cancer",
         "clean1": "Clean1", "new_thyroid": "New-Thyroid", "haberman": "Haberman", "liver": "Liver Disorder",
         "pima": "Pima Diabetes"}
# score key in the CSV files and run summaries -> (English name, colour, point shape)
SCORES = {"DDCL Point": ("DDCL Point", "#257de0", "circle"), "DDCL Density": ("DDCL Density", "#f47230", "square")}
CHART_NAME = "ddcl_spearman_ci"
CHART_FIELDS = ["dataset", "score", "spearman", "ci_low", "ci_high"]
SUMMARY_RUN = "e2_score_difficulty_spearman_summary"
TITLE = "Do the DDCL Difficulty Scores Measure Difficulty?"
DESCRIPTION = ("Spearman correlation between the DDCL difficulty scores and the held-out difficulty of No Curriculum "
               "networks on real tabular datasets.")


def read_rows(name: str) -> list[dict]:
    """Rows of one result CSV of experiment E2."""
    with open(RESULTS / f"{name}.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """GitHub-style markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def spearman_cells() -> dict:
    """Pooled Spearman rows of correlation.csv, keyed by (dataset, score)."""
    return {(r["dataset"], r["score"]): r for r in read_rows("correlation")
            if r["group"] == "gộp" and r["method"] == "spearman" and r["score"] in SCORES}


def correlation_table(datasets: list[str]) -> str:
    """Pooled Spearman correlation with its bootstrap 95% interval, one row per dataset and one column per score."""
    cells = spearman_cells()
    rows = [[LABEL[d]] + [f"{float(c['r']):.2f} [{float(c['ci_low']):.2f}, {float(c['ci_high']):.2f}]"
                          for c in (cells[(d, s)] for s in SCORES)] for d in datasets]
    return markdown_table(["Dataset", *(name for name, _, _ in SCORES.values())], rows)


def chart_spec() -> dict:
    """
    Vega-Lite specification of the combined dot plot: one row per dataset, one point and 95% interval per score.

    Returns:
        The specification; ``${field:...}`` placeholders are bound to the table columns in CHART_FIELDS.
    """
    scale = {"domain": [name for name, _, _ in SCORES.values()]}
    x_axis = {"type": "quantitative", "scale": {"domain": [-0.2, 1.0]},
              "title": "Spearman correlation between DDCL score and held-out difficulty (95% CI)"}
    tooltip = [{"field": "${field:dataset}", "type": "nominal", "title": "Dataset"},
               {"field": "${field:score}", "type": "nominal", "title": "Score"},
               {"field": "${field:spearman}", "type": "quantitative", "title": "Spearman", "format": ".3f"},
               {"field": "${field:ci_low}", "type": "quantitative", "title": "95% CI low", "format": ".3f"},
               {"field": "${field:ci_high}", "type": "quantitative", "title": "95% CI high", "format": ".3f"}]
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"name": "wandb"},
        "title": "${string:title}",
        "width": "container",
        "height": "container",
        "encoding": {
            "y": {"field": "${field:dataset}", "type": "nominal", "sort": None, "title": None,
                  "axis": {"labelLimit": 220}},
            "yOffset": {"field": "${field:score}", "type": "nominal", "scale": scale},
            "color": {"field": "${field:score}", "type": "nominal", "title": None, "legend": {"orient": "top"},
                      "scale": {**scale, "range": [color for _, color, _ in SCORES.values()]}},
            "tooltip": tooltip,
        },
        "layer": [
            {"mark": {"type": "rule", "strokeWidth": 2},
             "encoding": {"x": {"field": "${field:ci_low}", **x_axis}, "x2": {"field": "${field:ci_high}"}}},
            {"mark": {"type": "point", "filled": True, "size": 110, "opacity": 1},
             "encoding": {"x": {"field": "${field:spearman}", **x_axis},
                          "shape": {"field": "${field:score}", "type": "nominal", "legend": None,
                                    "scale": {**scale, "range": [shape for _, _, shape in SCORES.values()]}}}},
            {"mark": {"type": "text", "align": "left", "dx": 7},
             "encoding": {"x": {"field": "${field:ci_high}", **x_axis},
                          "text": {"field": "${field:spearman}", "type": "quantitative", "format": ".2f"}}},
        ],
    }


def create_chart(api, entity: str) -> str:
    """Create the chart preset once and return its id ``<entity>/<name>``; an existing preset is reused."""
    try:
        return api.create_custom_chart(entity=entity, name=CHART_NAME, display_name="DDCL Spearman with 95% CI",
                                       spec_type="vega2", access="public", spec=chart_spec())
    except Exception as exc:
        if "exist" not in str(exc).lower() and "duplicate" not in str(exc).lower():
            raise
        return f"{entity}/{CHART_NAME}"


def log_summary_run(wandb, entity: str, project: str) -> None:
    """Log the numbers of the combined chart to the summary run shown in the report."""
    cells = spearman_cells()
    run = wandb.init(entity=entity, project=project, id=SUMMARY_RUN, name=SUMMARY_RUN, resume="allow",
                     tags=["empirical", "score_difficulty", "real"],
                     config={"run_id": SUMMARY_RUN, "experiment": "score_spearman_summary",
                             "source_experiment": "score_vs_heldout_difficulty", "datasets": INCLUDED})
    data = [[LABEL[d], s, *(float(cells[(d, s)][k]) for k in ("r", "ci_low", "ci_high"))]
            for d in INCLUDED for s in SCORES]
    run.log({"spearman_table": wandb.Table(columns=CHART_FIELDS, data=data)})
    for d in INCLUDED:
        for s in SCORES:
            for key in ("r", "ci_low", "ci_high"):
                run.summary[f"{d}/{s}/{key}"] = float(cells[(d, s)][key])
    run.finish()


def diagnostics_table() -> str:
    """Checks on the difficulty measure itself, one row per dataset."""
    rows = [[LABEL[r["dataset"]], r["n"], f"{100 * float(r['balanced_accuracy']):.1f}", f"{float(r['log_loss']):.3f}",
             f"{float(r['brier_skill']):.2f}", f"{float(r['ece']):.3f}", f"{float(r['split_half_pearson']):.2f}",
             r["n_hard"], "yes" if r["included"] == "True" else "no"] for r in read_rows("diagnostics")]
    return markdown_table(["Dataset", "Samples", "Balanced acc. (%)", "Log-loss", "Brier skill", "ECE",
                           "Split-half r", "Difficulty > 0.5", "Included"], rows)


def build_blocks(wr, entity: str, project: str) -> list:
    """All blocks of the report."""

    def source_runs(dataset: str):
        ids = ", ".join(f"'{dataset}_no_curriculum_s{seed}_geometry_score'" for seed in SEEDS)
        return wr.Runset(entity=entity, project=project, name=LABEL[dataset], filters=f"Config('run_id') in [{ids}]")

    blocks = [
        wr.H1(text=TITLE),
        wr.P(text="DDCL Point and DDCL Density rate a sample from its distance to the centre of its own class only. "
                  "How hard a sample is to classify depends on p(y|x), which involves every class. This experiment "
                  "measures whether the order given by the scores follows the difficulty that trained networks meet."),
        wr.H2(text="Method"),
        wr.UnorderedList(items=[
            "Difficulty of a sample: the mean of 1 - p(true class) over the No Curriculum networks that did not train "
            "on it (the sample is in the validation or test part of that seed; 30 seeds, 70/20/10 stratified split). "
            "Validation is only monitored, there is no early stopping or model selection.",
            "Every score of a held-out sample is built from the training part of the same seed only.",
            "DDCL Point: normalised distance to the centre of the sample's class. DDCL Density: position of the sample "
            "in the DDCL Density order (denser bins first, nearer samples first inside a bin).",
            "Statistic: Spearman rank correlation between score and difficulty over the samples of a dataset, with a "
            "bootstrap 95% interval over samples.",
            "A dataset enters the conclusion when the mean test balanced accuracy of No Curriculum is at least 90%.",
        ]),
        wr.H2(text="Result: datasets above the threshold"),
        wr.MarkdownBlock(text=correlation_table(INCLUDED)),
        wr.PanelGrid(
            runsets=[wr.Runset(entity=entity, project=project, name="Spearman summary",
                               filters="Config('experiment') = 'score_spearman_summary'")],
            panels=[wr.CustomChart(query={"summaryTable": {"tableKey": "spearman_table"}},
                                   chart_name=f"{entity}/{CHART_NAME}",
                                   chart_fields={name: name for name in CHART_FIELDS},
                                   chart_strings={"title": "DDCL scores against held-out difficulty"},
                                   layout=wr.Layout(x=0, y=0, w=24, h=12))]),
        wr.UnorderedList(items=[
            "The monotone relation is weak: the highest correlation is 0.34 (DDCL Point on Cancer).",
            "On Breast Cancer Diagnostic, Clean1 and New-Thyroid the 95% intervals of both scores contain zero.",
            "Banknote and Cancer show a positive but low correlation.",
        ]),
    ]
    blocks += [
        wr.H2(text="Datasets below the threshold"),
        wr.P(text="Reported for completeness; the networks are too weak there for their errors to define difficulty."),
        wr.MarkdownBlock(text=correlation_table(EXCLUDED)),
        wr.H2(text="Checks on the difficulty measure"),
        wr.MarkdownBlock(text=diagnostics_table()),
        wr.H2(text="Limits"),
        wr.UnorderedList(items=[
            "The true p(y|x) cannot be verified on real data; the difficulty here is that of one network architecture.",
            "Banknote has no sample with difficulty above 0.5, so its ranking mostly separates very small values.",
            "A low rank correlation does not by itself mean that the training order lowers accuracy.",
        ]),
        wr.H2(text="Source runs: the No Curriculum networks"),
        wr.PanelGrid(runsets=[source_runs(d) for d in INCLUDED], panels=[
            wr.LinePlot(title="Validation accuracy per epoch", x="epoch", y=["val_accuracy"],
                        layout=wr.Layout(x=0, y=0, w=24, h=8)),
        ]),
    ]
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating one")
    ap.add_argument("--print-tables", action="store_true", help="print the tables and stop; W&B is not contacted")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.print_tables:
        print(correlation_table(INCLUDED), correlation_table(EXCLUDED), diagnostics_table(), sep="\n\n")
        return

    from sync_wandb import read_env_key

    os.environ.setdefault("WANDB_REPORT_API_ENABLE_V2", "True")
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key
    import wandb
    import wandb_workspaces.reports.v2 as wr

    entity = a.entity or wandb.Api(timeout=60).default_entity
    log_summary_run(wandb, entity, a.project)
    create_chart(wandb.Api(timeout=60), entity)
    blocks = build_blocks(wr, entity, a.project)
    if a.update_url:
        # the "?" of the title would be read as the start of a query string; the part after "--" identifies the report
        report = wr.Report.from_url(a.update_url.replace("?--", "--"))
        report.description, report.blocks = DESCRIPTION, blocks
    else:
        report = wr.Report(entity=entity, project=a.project, title=TITLE, description=DESCRIPTION, blocks=blocks)
    report.save()
    url = report.url.replace("\\", "/")
    print("Report:", url)

    text = README.read_text(encoding="utf-8")
    if PLACEHOLDER in text:
        README.write_text(text.replace(PLACEHOLDER, f"[{TITLE}]({url})"), encoding="utf-8", newline="\n")
        print("README.md: đã điền link Report vào dòng E2")


if __name__ == "__main__":
    main()
