"""Publish the W&B Report of the training-order experiment: training loss and validation accuracy per dataset.

Every dataset gets two charts (mean over 30 seeds) with four lines, each line one run set of 30 runs:

    No Curriculum           config.order_variant = nc_class
    DDCL Point              config.order_variant = ddcl_point
    DDCL Density            config.order_variant = ddcl_density
    Model-based difficulty  config.order_variant = oracle_easy

Source runs (upload them first with tools/wandb/sync_wandb.py), written by
tools/experiment/oracle_order_run.py, oracle_order_class_nc.py (clean1) and oracle_order_multi.py (other datasets).

    python tools/report/wandb_oracle_order_report.py                         # create the report
    python tools/report/wandb_oracle_order_report.py --update-url <url>      # edit it in place

Run from the repository root. Needs wandb-workspaces (use .venv-wandb). API key: WANDB_API_KEY, .env (never
printed) or ``wandb login``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "wandb"))
from sync_wandb import read_env_key  # noqa: E402

DATASETS = {"clean1": "Clean1", "banknote": "Banknote", "breast_cancer_diagnostic": "Breast Cancer Diagnostic",
            "cancer": "Cancer", "new_thyroid": "New-Thyroid"}
# config.order_variant -> (line name, colour)
LINES = {"nc_class": ("No Curriculum", "#191919"), "ddcl_point": ("DDCL Point", "#257de0"),
         "ddcl_density": ("DDCL Density", "#f47230"), "oracle_easy": ("Model-based difficulty", "#00b894")}
# history key -> (chart title, y axis title)
CHARTS = {"train_eval_loss": ("Training loss", "Loss on the whole training set"),
          "val_accuracy": ("Accuracy", "Validation accuracy")}
TITLE = "Training Order by Model-Based Difficulty: Loss and Accuracy per Dataset"
DESCRIPTION = ("Training loss and validation accuracy of No Curriculum, DDCL Point, DDCL Density and an order given "
               "by the difficulty that trained networks assign to each sample.")


def build_blocks(wr, entity: str, project: str) -> list:
    """All blocks of the report."""
    blocks = [
        wr.H1(text=TITLE),
        wr.H2(text="The four training orders"),
        wr.UnorderedList(items=[
            "No Curriculum: the training samples are kept grouped by class, in the same order in every epoch, "
            "without shuffling.",
            "DDCL Point: samples ordered by the normalised distance to the centre of their class.",
            "DDCL Density: samples ordered by the density bins of that distance (denser bins first).",
            "Model-based difficulty: samples ordered from easy to hard. The difficulty of a training sample is the "
            "mean of 1 - p(true class) from No Curriculum networks that did not train on it (10-fold stratified "
            "cross-validation inside the training split, repeated 3 times).",
        ]),
        wr.H2(text="Settings"),
        wr.UnorderedList(items=[
            "30 seeds per order and dataset; every line is the mean over the 30 runs.",
            "Stratified 70/20/10 split; the same split and seed for the four orders.",
            "The authors' network architecture for each dataset, 200 epochs, batch size 32, Adam (learning rate "
            "0.001, eps 1e-7).",
            "The batch order is fixed over the epochs; SMOTE and self-paced learning are off.",
            "Training loss: loss on the whole training set in evaluation mode after each epoch. Accuracy: validation "
            "accuracy, only monitored (no early stopping or model selection).",
        ]),
    ]
    for dataset, label in DATASETS.items():
        runsets = [wr.Runset(entity=entity, project=project, name=name, groupby=["config.order_variant"],
                             filters=f"Config('dataset_id') = '{dataset}' and Config('order_variant') = '{variant}' "
                                     "and State = 'finished'")
                   for variant, (name, _) in LINES.items()]
        colors = {wr.RunsetGroup(runset_name=name,
                                 keys=(wr.RunsetGroupKey(key=wr.Config("order_variant"), value=variant),)): color
                  for variant, (name, color) in LINES.items()}
        panels = [wr.LinePlot(title=f"{label}: {title.lower()}", x="epoch", y=[key], title_x="Epoch",
                              title_y=axis, range_x=(0, 200), smoothing_type="none", groupby_aggfunc="mean",
                              groupby_rangefunc="none", legend_template="${runsetName}", legend_position="south",
                              layout=wr.Layout(x=12 * i, y=0, w=12, h=10))
                  for i, (key, (title, axis)) in enumerate(CHARTS.items())]
        blocks += [wr.H2(text=label), wr.PanelGrid(runsets=runsets, panels=panels, custom_run_colors=colors)]
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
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
    import wandb_workspaces.reports.v2 as wr

    entity = a.entity or wandb.Api(timeout=60).default_entity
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
