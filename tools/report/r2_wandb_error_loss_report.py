"""Publish a W&B Report with the "error loss" (train_loss vs epoch) charts of every dataset.

Each dataset gets two charts, both averaged over all seeds (one mean line per strategy):
  * Curriculum : no_curriculum, ddcl_density, ddcl_point
  * Self-paced : self_paced, sp_ddcl_density, sp_ddcl_point
Every chart sits in a PanelGrid whose Runset filters the project's runs by config.dataset_id and
config.strategy, so the runs behind the chart are listed (with links) right under it.

    python tools/report/r2_wandb_error_loss_report.py --dry-run     # count runs, upload nothing
    python tools/report/r2_wandb_error_loss_report.py               # create the report
    python tools/report/r2_wandb_error_loss_report.py --skip-count --update-url <report url>   # fast, in place

Needs ``pip install wandb-workspaces`` and a recent wandb (use ML/.venv-wandb). API key: WANDB_API_KEY,
the ``WANDB_API_KEY=`` line of .env (never printed), or a previous ``wandb login``.
Each run creates a NEW report; delete old copies in the W&B UI.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sync_wandb import read_env_key  # noqa: E402  (no dddcl import, see its docstring)

DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer",
            "clean1", "liver", "pima", "optical_digits", "isolet"]
LABEL = {
    "haberman": "Haberman's Survival", "new_thyroid": "New-Thyroid", "banknote": "Banknote",
    "breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "liver": "Liver Disorder",
    "pima": "Pima Indians Diabetes", "isolet": "ISOLET", "optical_digits": "Optical Digits", "clean1": "Clean1",
}
GROUPS = {
    "Curriculum": ["no_curriculum", "ddcl_density", "ddcl_point"],
    "Self-paced": ["self_paced", "sp_ddcl_density", "sp_ddcl_point"],
}
METRIC = "train_loss"
LIGHT = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer", "clean1", "liver", "pima"]
ARCH_TITLE = "Error Loss per Dataset with the Authors' Architecture"
ARCH_DESCRIPTION = ("Training error loss (train_loss vs. epoch) of the group's pipeline when only the network "
                    "architecture is replaced by the authors' tuned architecture, on 8 datasets. Each dataset has two "
                    "charts, Curriculum and Self-paced, showing the mean over 30 seeds per strategy; the source runs "
                    "of every chart are listed right below it.")
DESCRIPTION = ("Training error loss (train_loss vs. epoch) of the Dynamic DDCL reproduction on 10 datasets. "
               "Each dataset has two charts, Curriculum and Self-paced, showing the mean over 30 seeds per strategy; "
               "the source runs of every chart are listed right below it.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def count_runs(api, path: str, datasets: list[str], author_arch: bool) -> Counter:
    """Finished runs per (dataset_id, strategy), counted by the server with the same filter as the run sets.

    One cheap count query per cell (a few seconds in total). Downloading every run to count seeds takes ~20 min.
    """
    arch = ([{"config.architecture": "author_tuned"}] if author_arch else
            [{"config.architecture": {"$ne": "author_tuned"}}, {"config.train_order": {"$ne": "class_blocks"}},
             {"config.pace_policy": {"$ne": "author_intended_v1"}}])
    counts: Counter = Counter()
    for ds in datasets:
        for strategies in GROUPS.values():
            for st in strategies:
                flt = {"$and": [{"state": "finished"}, {"config.dataset_id": ds}, {"config.strategy": st}, *arch]}
                counts[(ds, st)] = len(api.runs(path, filters=flt, per_page=1))
    return counts


def runset_filter(dataset: str, strategies: list[str], author_arch: bool = False) -> str:
    names = ", ".join(f"'{s}'" for s in strategies)
    # The architecture runs (config.architecture = author_tuned) share dataset_id and strategy with the official
    # runs, so every run set selects one family explicitly.
    # Official runs are also separated from the class-block runs (config.train_order = class_blocks) and from the
    # authors-style SPL runs (config.pace_policy = author_intended_v1).
    arch = ("= 'author_tuned'" if author_arch else
            "!= 'author_tuned' and Config('train_order') != 'class_blocks' "
            "and Config('pace_policy') != 'author_intended_v1'")
    return (f"Config('dataset_id') = '{dataset}' and Config('strategy') in [{names}] "
            f"and Config('architecture') {arch} and State = 'finished'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--author-arch", action="store_true",
                    help="plot the runs trained with the authors' architecture (config.architecture = author_tuned, "
                         "the 8 light datasets) instead of the official fixed-MLP runs")
    ap.add_argument("--datasets", nargs="+", default=None, choices=DATASETS,
                    help="default: all 10 datasets, or the 8 light ones with --author-arch")
    ap.add_argument("--title", default=None)
    ap.add_argument("--description", default=None)
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating a new one")
    ap.add_argument("--min-seeds", type=int, default=30, help="abort if a (dataset, strategy) has fewer finished runs")
    ap.add_argument("--dry-run", action="store_true", help="count runs and print the filters, create nothing")
    a = ap.parse_args()
    if a.datasets is None:
        a.datasets = [d for d in DATASETS if d in LIGHT] if a.author_arch else DATASETS
    explicit_title = a.title is not None  # an update keeps the report's title (links already shared) unless --title is given
    a.title = a.title or (ARCH_TITLE if a.author_arch else "Error Loss per Dataset")
    a.description = a.description or (ARCH_DESCRIPTION if a.author_arch else DESCRIPTION)

    setup_auth()
    import wandb

    api = wandb.Api(timeout=60)
    entity = a.entity or api.default_entity
    counts = count_runs(api, f"{entity}/{a.project}", a.datasets, a.author_arch)
    print(f"Entity: {entity}  Project: {a.project}  runs: {'author architecture' if a.author_arch else 'official'}")
    short = []
    for ds in a.datasets:
        for group, strategies in GROUPS.items():
            n = [counts[(ds, s)] for s in strategies]
            print(f"{ds:26s} {group:11s} runs per strategy {n}")
            short += [(ds, s) for s, k in zip(strategies, n) if k < a.min_seeds]
    if short:
        print(f"\nFewer than {a.min_seeds} finished runs for: {short}")
        sys.exit("Aborting: fix or lower --min-seeds.")
    if a.dry_run:
        for ds in a.datasets:
            for group, strategies in GROUPS.items():
                print(f"[filter] {ds}/{group}: {runset_filter(ds, strategies, a.author_arch)}")
        return

    import wandb_workspaces.reports.v2 as wr

    arch_note = (["Network: the authors' tuned architecture for each dataset (hidden layers, activations and dropout "
                  "taken from the authors' repository). Everything else is the group's own pipeline: data splits, "
                  "training order, optimiser, loss, curriculum and self-paced settings. The runs have "
                  "config.architecture = author_tuned and ids ending in _author_arch."]
                 if a.author_arch else [])
    blocks = [
        wr.H1(text=a.title),
        wr.P(text=f"Each dataset has two charts of the error loss ({METRIC} vs. epoch): the Curriculum group "
                  "(No Curriculum, DDCL-Density, DDCL-Point) and the Self-paced group (Self-Paced, SP DDCL-Density, "
                  "SP DDCL-Point). Each line is the mean over all seeds of one strategy. The run table under every "
                  "chart lists the source runs (click a run name to open it)."),
        wr.H2(text="What is plotted"),
        wr.UnorderedList(items=[
            f"Error loss = the {METRIC} metric logged at the end of every training epoch (the loss of the first "
            "pass over the training data). The x-axis is the epoch; a lower and faster-decaying curve means the "
            "model fits the training data better and sooner.",
            "Each line is the mean over all seeds (30 per strategy) of one strategy; runs are grouped by "
            "config.strategy. Hover over a chart to read the values at an epoch.",
            "The two groups mirror the local error-loss figures of this project: the Curriculum group compares "
            "the no-curriculum baseline with the two DDCL variants, and the Self-paced group compares "
            "self-paced learning with the two self-paced DDCL variants.",
            *arch_note,
        ]),
        wr.H2(text="Strategies"),
        wr.UnorderedList(items=[
            "No Curriculum (no_curriculum): baseline trained on all samples without any curriculum.",
            "DDCL-Density (ddcl_density) and DDCL-Point (ddcl_point): dynamic data-driven curriculum learning, "
            "with the density-based and the point-based variant.",
            "Self-Paced (self_paced): self-paced learning baseline, where the model itself decides which "
            "samples are easy enough to learn at each epoch.",
            "SP DDCL-Density (sp_ddcl_density) and SP DDCL-Point (sp_ddcl_point): self-paced learning combined "
            "with the density-based and the point-based DDCL variant.",
        ]),
        wr.H2(text="Source runs"),
        wr.P(text="Every chart is backed by a run set that filters the project's finished runs by "
                  "config.dataset_id, config.strategy and config.architecture. Run ids follow the pattern "
                  + ("<dataset>_<strategy>_s<seed>_author_arch, for example banknote_ddcl_density_s0_author_arch"
                     if a.author_arch else
                     "<dataset>_<strategy>_s<seed>, for example banknote_ddcl_density_s0")
                  + ". The filter and the number of runs used are written under each chart."),
    ]
    for ds in a.datasets:
        blocks.append(wr.H2(text=LABEL[ds]))
        for group, strategies in GROUPS.items():
            flt = runset_filter(ds, strategies, a.author_arch)
            n = sum(counts[(ds, s)] for s in strategies)
            blocks.append(wr.P(text=f"{group} group on {LABEL[ds]}: {', '.join(strategies)}. "
                                    f"Mean {METRIC} per epoch over all seeds."))
            blocks.append(wr.PanelGrid(
                runsets=[wr.Runset(entity=entity, project=a.project, name=f"{LABEL[ds]} – {group}",
                                   filters=flt, groupby=["config.strategy"])],
                panels=[wr.LinePlot(title=f"Error loss for {LABEL[ds]} – {group}", x="epoch", y=[METRIC],
                                    groupby=wr.Config("strategy"), groupby_aggfunc="mean",
                                    title_x="Epoch", title_y="Loss", layout=wr.Layout(x=0, y=0, w=24, h=8))],
            ))
            blocks.append(wr.P(text=f"Source runs: project {a.project}, filter {flt} ({n} finished runs)."))

    if a.update_url:
        report = wr.Report.from_url(a.update_url)
        report.description, report.blocks = a.description, blocks
        if explicit_title:
            report.title = a.title
        report.save()
    else:
        report = wr.Report(entity=entity, project=a.project, title=a.title, description=a.description, blocks=blocks)
        report.save()
    print("\nReport:", report.url)


if __name__ == "__main__":
    main()
