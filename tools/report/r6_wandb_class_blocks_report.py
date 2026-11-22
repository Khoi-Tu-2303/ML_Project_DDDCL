"""Publish the W&B Report: class-ordered training data vs shuffled data (No Curriculum, DDCL-Point, DDCL-Density).

The class-block runs of outputs/runs_final_class_blocks are uploaded under the id ``<dataset>_<strategy>_s<seed>_class_blocks``
(the plain id belongs to the official run) with config.train_order = class_blocks. Every dataset gets three error-loss
charts (train_loss against epoch, mean over seeds), each with its run table under it:

  A   No Curriculum: shuffled vs class blocks (two run sets, one line each)
  B1  No Curriculum, DDCL-Point, DDCL-Density, shuffled order      (one run set, three lines)
  B2  No Curriculum, DDCL-Point, DDCL-Density, class-block order   (one run set, three lines)

    python tools/report/r6_wandb_class_blocks_report.py                              # create a new report
    python tools/report/r6_wandb_class_blocks_report.py --update-url <report url>    # edit it in place (keeps the title)
    python tools/report/r6_wandb_class_blocks_report.py --final --update-url <url>   # drop the draft notes

Run set filters (live, evaluated by W&B):
  shuffled     the strategy, not author architecture, train_order is not class_blocks
  class blocks the strategy, train_order = class_blocks
If the runs are uploaded to another project, pass --blocks-project <name> (and --blocks-entity if needed).
An update keeps the report's title (its links are shared): the title changes only if --title is given.
Needs wandb-workspaces (use ML/.venv-wandb). API key: WANDB_API_KEY, .env (never printed) or ``wandb login``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sync_wandb import read_env_key  # noqa: E402  (no dddcl import, see its docstring)

os.environ.setdefault("WANDB_REPORT_API_ENABLE_V2", "True")  # silence the v1 deprecation notice

DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer",
            "clean1", "liver", "pima", "optical_digits", "isolet"]
LABEL = {
    "haberman": "Haberman's Survival", "new_thyroid": "New-Thyroid", "banknote": "Banknote",
    "breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "liver": "Liver Disorder",
    "pima": "Pima Indians Diabetes", "isolet": "ISOLET", "optical_digits": "Optical Digits", "clean1": "Clean1",
}
STRATEGIES = ["no_curriculum", "ddcl_point", "ddcl_density"]
TITLE = "Class-Ordered Training Data on No Curriculum per Dataset"
DESCRIPTION = ("Error loss of the No Curriculum baseline, DDCL-Point and DDCL-Density when the training rows are "
               "shuffled versus sorted into class blocks, for every benchmark dataset. Every chart is backed by "
               "run sets listing its source runs.")
DRAFT_NOTE = ("DRAFT. The class-block runs are not uploaded to W&B yet, so their curves are empty. "
              "The shuffled baseline is already live. The charts fill in automatically once the runs are uploaded.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def strategy_clause(strategies: list[str]) -> str:
    if len(strategies) == 1:
        return f"Config('strategy') = '{strategies[0]}'"
    return "Config('strategy') in [" + ", ".join(f"'{s}'" for s in strategies) + "]"


def shuffled_filter(dataset: str, strategies: list[str]) -> str:
    # The architecture and class-block runs share dataset_id and strategy with the official runs: exclude them.
    return (f"Config('dataset_id') = '{dataset}' and {strategy_clause(strategies)} "
            "and Config('architecture') != 'author_tuned' and Config('train_order') != 'class_blocks' "
            "and State = 'finished'")


def blocks_filter(dataset: str, strategies: list[str]) -> str:
    return (f"Config('dataset_id') = '{dataset}' and {strategy_clause(strategies)} "
            "and Config('train_order') = 'class_blocks' and State = 'finished'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl", help="project of the shuffled baseline and of the report")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--blocks-project", default=None, help="project holding the class-block runs (default: --project)")
    ap.add_argument("--blocks-entity", default=None, help="entity holding the class-block runs (default: --entity)")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--title", default=None, help="default: the built-in title; an update keeps the report's title unless given")
    ap.add_argument("--description", default=DESCRIPTION)
    ap.add_argument("--final", action="store_true", help="drop the draft notes (use once the runs are uploaded)")
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating one")
    a = ap.parse_args()

    explicit_title = a.title is not None
    a.title = a.title or TITLE
    sys.stdout.reconfigure(encoding="utf-8")
    setup_auth()
    import wandb

    entity = a.entity or wandb.Api(timeout=60).default_entity
    b_entity, b_project = a.blocks_entity or entity, a.blocks_project or a.project
    print(f"Entity: {entity}  Project: {a.project}  class-block runs: {b_entity}/{b_project}")

    import wandb_workspaces.reports.v2 as wr

    def shuffled(name: str, ds: str, strategies: list[str]):
        return wr.Runset(entity=entity, project=a.project, name=name, filters=shuffled_filter(ds, strategies),
                         groupby=["config.strategy"])

    def blocks(name: str, ds: str, strategies: list[str]):
        return wr.Runset(entity=b_entity, project=b_project, name=name, filters=blocks_filter(ds, strategies),
                         groupby=["config.strategy"])

    def chart(title: str, **kw):
        return wr.LinePlot(title=title, x="epoch", y=["train_loss"], title_x="Epoch", title_y="Loss",
                           layout=wr.Layout(x=0, y=0, w=24, h=8), **kw)

    draft = [] if a.final else [wr.CalloutBlock(text=DRAFT_NOTE)]
    to_add = [] if a.final else [
        wr.H2(text="To be added"),
        wr.UnorderedList(items=[
            "Upload of the class-block runs of the group's pipeline (the run sets below pick them up by filter).",
            "Results of the ablation on the authors' own code (shuffle and tail handling), now only local files.",
        ]),
    ]
    page = [
        wr.H1(text=a.title),
        *draft,
        wr.P(text="The No Curriculum baseline, DDCL-Point and DDCL-Density are trained on the same data in two "
                  "orders: shuffled at random (the group's default) and sorted into class blocks, where samples of "
                  "the same class are contiguous in every epoch, as in the authors' code. Only the order of the "
                  "training rows changes; the network, optimiser, loss and number of epochs stay the same."),
        wr.H2(text="What is compared"),
        wr.UnorderedList(items=[
            "Shuffled: the official runs of this project (No Curriculum, DDCL-Point, DDCL-Density).",
            "Class blocks: the same strategies with config.train_order = class_blocks; their run ids end in "
            "_class_blocks.",
            "First chart of each dataset: No Curriculum, shuffled against class blocks.",
            "Second and third chart: No Curriculum, DDCL-Point and DDCL-Density together, the second with shuffled "
            "rows and the third with class blocks.",
            "Every chart plots the error loss (train_loss against epoch), mean over seeds; the run table under it "
            "lists the source runs.",
        ]),
        *to_add,
        wr.H2(text="Per dataset"),
    ]
    for ds in a.datasets:
        page.append(wr.H3(text=LABEL[ds]))
        # A: two run sets, one line each; no panel-level grouping (it would merge the two run sets).
        page.append(wr.PanelGrid(
            runsets=[shuffled("Shuffled", ds, ["no_curriculum"]), blocks("Class blocks", ds, ["no_curriculum"])],
            panels=[chart(f"Error loss for {LABEL[ds]}: No Curriculum, shuffled vs class blocks",
                          legend_template="${runsetName}")],
        ))
        # B1 and B2: one run set each, grouped by strategy (three lines).
        page.append(wr.PanelGrid(
            runsets=[shuffled("Shuffled", ds, STRATEGIES)],
            panels=[chart(f"Error loss for {LABEL[ds]}: shuffled",
                          groupby=wr.Config("strategy"), groupby_aggfunc="mean")],
        ))
        page.append(wr.PanelGrid(
            runsets=[blocks("Class blocks", ds, STRATEGIES)],
            panels=[chart(f"Error loss for {LABEL[ds]}: class blocks",
                          groupby=wr.Config("strategy"), groupby_aggfunc="mean")],
        ))

    if a.update_url:
        report = wr.Report.from_url(a.update_url)
        report.description, report.blocks = a.description, page
        if explicit_title:
            report.title = a.title
        report.save()
    else:
        report = wr.Report(entity=entity, project=a.project, title=a.title, description=a.description, blocks=page)
        report.save()
    print("\nReport:", report.url.replace("\\", "/"))


if __name__ == "__main__":
    main()
