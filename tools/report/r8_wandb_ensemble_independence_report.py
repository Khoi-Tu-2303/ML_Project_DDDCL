"""Publish the W&B Report: independent initialisation and validation split in the ensembles, on the authors' data.

Source experiments: tools/ensemble_gap/e7_group_pipeline_on_author_files.py (condition S) and e8_init_independence.py
(cells I, V, IV), protocol A (the train and test files of the authors), 4 datasets x seeds 0-9. They are local JSON
files that were imported to W&B as runs ``<dataset>_<ensemble>_s<seed>_indep_A_<cell>`` (tag ``imported``); every record
gives one DDCL Ensemble run and one Standard Ensemble run. Config keys of the imported runs:

    ensemble          ddcl_6strategy | standard_nn_svm
    data_protocol     author_files
    member_init       shared | independent     (weight initialisation of the member networks)
    member_split      shared | independent     (random 20% validation split of the members)
    ensemble_condition  A-S | A-I | A-V | A-IV

Every dataset gets two charts (box plot of summary.test_accuracy over seeds), one for the Standard Ensemble and one for
the DDCL Ensemble, each with five run sets:

    Group (official runs, the group's 70/20/10 split)    S: authors' data    V: + independent split
    I: + independent initialisation                      IV: + both

    python tools/report/r8_wandb_ensemble_independence_report.py                              # create a new report
    python tools/report/r8_wandb_ensemble_independence_report.py --update-url <report url>    # edit it in place
    python tools/report/r8_wandb_ensemble_independence_report.py --final --update-url <url>   # drop the draft notes

An update keeps the report's title (its links are shared): the title changes only if --title is given.
If the runs are in another project, pass --exp-project <name> (and --exp-entity if needed).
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

DATASETS = ["haberman", "liver", "pima", "new_thyroid"]
LABEL = {"haberman": "Haberman", "liver": "Liver Disorder", "pima": "Pima Diabetes", "new_thyroid": "New-Thyroid"}
ENSEMBLES = {"standard_nn_svm": "Standard Ensemble", "ddcl_6strategy": "DDCL Ensemble"}
# run set name -> (member_init, member_split) of the imported runs
CONDITIONS = {
    "Authors' data": ("shared", "shared"),
    "Authors' data + independent split": ("shared", "independent"),
    "Authors' data + independent initialization": ("independent", "shared"),
    "Authors' data + independent initialization and split": ("independent", "independent"),
}
TITLE = "Independent Initialization and Validation Split in the DDCL Ensemble on the Authors' Data"
DESCRIPTION = ("Test accuracy of the Standard Ensemble and the DDCL Ensemble on the authors' data files, for the "
               "group's result, the authors' data, independent validation splits, independent weight initialisation "
               "and both, for every dataset with the authors' files. Every chart is backed by run sets listing its "
               "source runs.")
DRAFT_NOTE = ("DRAFT. The experiment runs are not uploaded to W&B yet, so their boxes are empty. The group's official "
              "ensemble runs are already live. The charts fill in automatically once the runs are uploaded.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def exp_filter(dataset: str, ensemble: str, init: str, split: str) -> str:
    return (f"Config('dataset_id') = '{dataset}' and Config('ensemble') = '{ensemble}' "
            f"and Config('data_protocol') = 'author_files' and Config('member_init') = '{init}' "
            f"and Config('member_split') = '{split}' and State = 'finished'")


def official_filter(dataset: str, ensemble: str) -> str:
    # Official runs have no data_protocol key (the imported runs always do), so != keeps exactly the official ones.
    return (f"Config('dataset_id') = '{dataset}' and Config('ensemble') = '{ensemble}' "
            "and Config('data_protocol') != 'author_files' and State = 'finished'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl", help="project of the official ensemble runs and of the report")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--exp-project", default=None, help="project holding the experiment runs (default: --project)")
    ap.add_argument("--exp-entity", default=None, help="entity holding the experiment runs (default: --entity)")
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
    x_entity, x_project = a.exp_entity or entity, a.exp_project or a.project
    print(f"Entity: {entity}  Project: {a.project}  experiment runs: {x_entity}/{x_project}")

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

    def runset(name: str, flt: str, own: bool):
        return wr.Runset(entity=entity if own else x_entity, project=a.project if own else x_project, name=name,
                         filters=flt, groupby=["config.ensemble"])

    draft = [] if a.final else [wr.CalloutBlock(text=DRAFT_NOTE)]
    to_add = [] if a.final else [
        wr.H2(text="To be added"),
        wr.UnorderedList(items=[
            "Upload of the experiment runs (the run sets below pick them up by filter).",
        ]),
    ]
    blocks = [
        wr.H1(text=a.title),
        *draft,
        wr.P(text="The authors' code trains the six member networks of the DDCL Ensemble independently: each network "
                  "has its own random weight initialisation and its own random validation split. The group's pipeline "
                  "gives all six networks the same seed, so they share both. This report starts from the authors' "
                  "own train and test files and changes one factor at a time in the group's pipeline, for both the "
                  "Standard Ensemble and the DDCL Ensemble."),
        wr.H2(text="What is compared"),
        wr.UnorderedList(items=[
            "Group: the official ensemble runs of this project, trained and tested on the group's own 70/20/10 split.",
            "Authors' data: the train and test files of the authors, with one shared seed for initialisation and one "
            "shared validation split (config.member_init = shared, config.member_split = shared).",
            "Authors' data + independent split: every member network holds out its own random 20% of the train file "
            "as validation (config.member_split = independent).",
            "Authors' data + independent initialization: every member starts from its own random weights "
            "(config.member_init = independent).",
            "Authors' data + independent initialization and split: both together, which is how the authors' code "
            "behaves.",
            "For the Standard Ensemble the settings apply to its network and to the rows its SVM learns from; for "
            "the DDCL Ensemble they apply to all six member networks.",
        ]),
        wr.H2(text="What is plotted"),
        wr.UnorderedList(items=[
            "Per dataset, two box plots of the test accuracy over seeds: one for the Standard Ensemble and one for "
            "the DDCL Ensemble, with one box per condition above.",
            "The official runs use all their seeds, the imported experiment runs use seeds 0 to 9. The run table "
            "under each chart lists the source runs.",
        ]),
        *to_add,
        wr.H2(text="Per dataset"),
    ]
    for ds in a.datasets:
        blocks.append(wr.H3(text=LABEL[ds]))
        for ensemble, ensemble_label in ENSEMBLES.items():
            runsets = [runset("Group", official_filter(ds, ensemble), True)]
            runsets += [runset(name, exp_filter(ds, ensemble, init, split), False)
                        for name, (init, split) in CONDITIONS.items()]
            blocks.append(wr.PanelGrid(runsets=runsets, panels=[
                BoxPlot(title=f"{ensemble_label} on {LABEL[ds]}", metrics=["test_accuracy"], orientation="v",
                        legend_template="${runsetName}", title_y="Test accuracy",
                        layout=wr.Layout(x=0, y=0, w=24, h=8)),
            ]))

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
