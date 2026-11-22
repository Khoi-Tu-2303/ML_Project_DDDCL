"""Publish the W&B Report: the group's SPL before and after the authors-style changes (warm-up + easy/hard scheme).

"Before" = the official runs of the three SPL strategies (config.pace_policy = replay_easy_then_union_v1).
"After"  = the same strategies with the authors' warm-up and the authors' use of the easy/hard sets, config.pace_policy =
           author_intended_v1 ("both" in tools/gap_analysis/spl_factor_ablation.py). These runs were imported from local
           files (ids ``<dataset>_<strategy>_s<seed>_spl_author``, tag ``imported``), 10 datasets x 3 strategies x 30 seeds.

Every dataset gets three charts that share the same two run sets (one line or box per strategy and version):
  * weight updates   bar chart of summary.total_optimizer_steps (mean, stddev range)
  * test accuracy    box plot of summary.test_accuracy over seeds
  * error loss       train_loss against epoch, mean over seeds

    python tools/report/r7_wandb_spl_author_report.py                              # create a new report
    python tools/report/r7_wandb_spl_author_report.py --update-url <report url>    # edit it in place (keeps the title)
    python tools/report/r7_wandb_spl_author_report.py --final --update-url <url>   # drop the draft notes

If the runs are in another project, pass --author-project <name> (and --author-entity if needed).
An update keeps the report's title (its links are shared): the title changes only if --title is given.
Box plots need a small subclass (wandb-workspaces has no public option): the Bar Chart panel stores ``plotStyle``.
Needs wandb-workspaces (use ML/.venv-wandb). API key: WANDB_API_KEY, .env (never printed) or ``wandb login``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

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
SPL = ["self_paced", "sp_ddcl_density", "sp_ddcl_point"]
BEFORE_POLICY, AFTER_POLICY = "replay_easy_then_union_v1", "author_intended_v1"
TITLE = "Authors-Style Self-Paced Learning per Dataset"
DESCRIPTION = ("Number of weight updates, test accuracy and error loss of self-paced learning in the group's pipeline "
               "before and after replacing the SPL algorithm by the authors' version (10-epoch warm-up and the "
               "authors' use of the easy set), for every benchmark dataset and every SPL strategy. Every chart is "
               "backed by run sets listing its source runs.")
DRAFT_NOTE = ("DRAFT. The authors-style SPL runs are not uploaded to W&B yet, so their curves and boxes are empty. "
              "The group's SPL runs are already live. The charts fill in automatically once the runs are uploaded.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def spl_filter(dataset: str, policy: str) -> str:
    names = ", ".join(f"'{s}'" for s in SPL)
    base = f"Config('dataset_id') = '{dataset}' and Config('strategy') in [{names}] and Config('pace_policy') = '{policy}'"
    # The architecture and class-block runs share dataset_id, strategy and pace_policy with the official runs.
    own = " and Config('architecture') != 'author_tuned' and Config('train_order') != 'class_blocks'"
    return base + (own if policy == BEFORE_POLICY else "") + " and State = 'finished'"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl", help="project of the group's SPL runs and of the report")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--author-project", default=None, help="project holding the authors-style runs (default: --project)")
    ap.add_argument("--author-entity", default=None, help="entity holding the authors-style runs (default: --entity)")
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
    x_entity, x_project = a.author_entity or entity, a.author_project or a.project
    print(f"Entity: {entity}  Project: {a.project}  authors-style runs: {x_entity}/{x_project}")

    import wandb_workspaces.reports.v2 as wr
    from pydantic import Field
    from wandb_workspaces.reports.v2 import internal

    class BoxConfig(internal.BarPlotConfig):
        plot_style: Optional[str] = "boxplot"  # serialised as plotStyle by the model's alias generator

    class BoxPanel(internal.BarPlot):
        config: BoxConfig = Field(default_factory=BoxConfig)

    class BoxPlot(wr.BarPlot):
        """Bar Chart panel drawn as a box plot (one box per group)."""

        def _to_model(self):
            m = super()._to_model()
            return BoxPanel(config=BoxConfig(**dict(m.config)), layout=m.layout, id=m.id, is_auto=m.is_auto)

    def runset(ds: str, name: str, policy: str, own: bool):
        return wr.Runset(entity=entity if own else x_entity, project=a.project if own else x_project, name=name,
                         filters=spl_filter(ds, policy), groupby=["config.strategy"])

    legend = "${runsetName}: ${config:strategy}"  # tells the before and after boxes of one strategy apart

    def panels(label: str):
        return [
            wr.BarPlot(title=f"Weight updates on {label}", metrics=["total_optimizer_steps"], orientation="v",
                       groupby_aggfunc="mean", groupby_rangefunc="stddev", legend_template=legend,
                       title_y="Optimizer steps", layout=wr.Layout(x=0, y=0, w=8, h=8)),
            BoxPlot(title=f"Test accuracy on {label}", metrics=["test_accuracy"], orientation="v",
                    legend_template=legend, title_y="Test accuracy", layout=wr.Layout(x=8, y=0, w=8, h=8)),
            wr.LinePlot(title=f"Error loss for {label}", x="epoch", y=["train_loss"], title_x="Epoch",
                        title_y="Loss", legend_template=legend, layout=wr.Layout(x=16, y=0, w=8, h=8)),
        ]

    draft = [] if a.final else [wr.CalloutBlock(text=DRAFT_NOTE)]
    to_add = [] if a.final else [
        wr.H2(text="To be added"),
        wr.UnorderedList(items=[
            "Upload of the authors-style SPL runs (the run sets below pick them up by filter).",
        ]),
    ]
    blocks = [
        wr.H1(text=a.title),
        *draft,
        wr.P(text="Self-paced learning (SPL) in the group's pipeline is compared before and after replacing the SPL "
                  "algorithm by the authors' version. Two things change: a warm-up in which the first epochs train "
                  "every batch in curriculum order without filtering, and the way the easy and hard sets are used. "
                  "The group re-scores the batches every epoch, trains the easy ones and then replays easy and hard "
                  "together in the same epoch. The authors score the batches once, train only the easy batches for "
                  "as many epochs as needed until the epoch loss falls below lambda, and bring the full data back in "
                  "the next epoch. Everything else stays the same: splits, network, optimiser, curriculum order and "
                  "seeds."),
        wr.H2(text="What is compared"),
        wr.UnorderedList(items=[
            "Before: the group's SPL, the official runs of the three SPL strategies (self_paced, sp_ddcl_density, "
            "sp_ddcl_point), config.pace_policy = replay_easy_then_union_v1.",
            "After: the same three strategies with both changes, config.pace_policy = author_intended_v1. Their run "
            "ids end in _spl_author and they are tagged imported, because they were rebuilt from local result files.",
            "Weight updates: the total number of optimizer steps of a run (total_optimizer_steps), mean over seeds.",
            "Test accuracy: box plot over seeds. Error loss: train_loss against epoch, mean over seeds.",
        ]),
        *to_add,
        wr.H2(text="Per dataset"),
    ]
    for ds in a.datasets:
        blocks.append(wr.H3(text=LABEL[ds]))
        blocks.append(wr.PanelGrid(
            runsets=[runset(ds, "Before: group SPL", BEFORE_POLICY, True),
                     runset(ds, "After: authors-style SPL", AFTER_POLICY, False)],
            panels=panels(LABEL[ds]),
        ))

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
