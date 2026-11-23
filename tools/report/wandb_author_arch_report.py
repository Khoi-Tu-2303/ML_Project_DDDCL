"""Publish a W&B Report: test accuracy of the group pipeline with the AUTHORS' architecture (box plots).

Source: the runs of tools/experiment/run_author_arch.py (tag ``author_arch``, config.architecture = author_tuned, run ids
``<dataset>_<strategy>_s<seed>_author_arch``), 6 strategies x 30 seeds on the 8 light datasets. Same layout as the
ensemble report (wandb_ensemble_report.py), but: one box plot per dataset (test accuracy per strategy), no paper table, and numbers appear
only inside the charts and run tables, not in the text.

    python tools/report/wandb_author_arch_report.py --dry-run                   # fetch + verify, create nothing
    python tools/report/wandb_author_arch_report.py                             # create the report
    python tools/report/wandb_author_arch_report.py --update-url <report url>   # edit it in place

Verification before upload: every W&B run's test_accuracy must equal metrics.json of the same run in
outputs/runs_author_arch, and every (dataset, strategy) needs the expected number of runs.

Box plots: wandb-workspaces has no public option for them, but the Bar Chart panel stores ``plotStyle``
("bar" | "boxplot" | "violin"), so a small subclass adds it. Needs wandb-workspaces (use .venv-wandb).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sync_wandb import read_env_key  # noqa: E402  (no dddcl import, see its docstring)

os.environ.setdefault("WANDB_REPORT_API_ENABLE_V2", "True")  # silence the v1 deprecation notice

DATASETS = ["breast_cancer_diagnostic", "cancer", "haberman", "liver", "pima", "new_thyroid", "clean1", "banknote"]
LABEL = {"breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "haberman": "Haberman",
         "liver": "Liver Disorder", "pima": "Pima Diabetes", "new_thyroid": "New-Thyroid", "clean1": "Clean1",
         "banknote": "Banknote"}
STRATEGIES = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
SUFFIX = "_author_arch"
RUNS_DIR = ROOT / "outputs" / "runs_author_arch"
TITLE = "Test Accuracy of the Group Pipeline with the Authors' Architecture on Benchmark Datasets"
DESCRIPTION = ("Test accuracy of the group's training pipeline when only the network architecture is replaced by the "
               "authors' tuned architecture, shown as box plots per strategy for every benchmark dataset. Every chart "
               "is backed by a run set listing its source runs.")


def setup_auth() -> None:
    """Force online mode (.env has WANDB_MODE=offline for training) and load the API key without printing it."""
    os.environ["WANDB_MODE"] = "online"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def fetch_author_arch(api, path: str) -> dict:
    """{run_id: (dataset, strategy, seed, test_accuracy)} for finished author_arch runs."""
    flt = {"$and": [{"state": "finished"}, {"tags": {"$in": ["author_arch"]}}]}
    out = {}
    for run in api.runs(path, filters=flt, per_page=100):
        out[run.id] = (run.config.get("dataset_id"), run.config.get("strategy"), run.config.get("seed"),
                       run.summary.get("test_accuracy"), run.config.get("architecture"))
    return out


def verify(runs: dict, n_seeds: int) -> list[str]:
    problems = []
    cells: dict = {}
    for run_id, (ds, st, seed, acc, arch) in runs.items():
        cells.setdefault((ds, st), set()).add(seed)
        if arch != "author_tuned":
            problems.append(f"{run_id}: config.architecture = {arch!r}")
        local = RUNS_DIR / run_id / "metrics.json"
        if acc is None:
            problems.append(f"{run_id}: no test_accuracy in the W&B summary")
        elif local.is_file():
            ref = float(json.loads(local.read_text(encoding="utf-8"))["test_accuracy"])
            if abs(ref - float(acc)) > 1e-9:
                problems.append(f"{run_id}: W&B {acc} != local {ref}")
        else:
            problems.append(f"{run_id}: no local metrics.json to compare")
    for ds in DATASETS:
        for st in STRATEGIES:
            n = len(cells.get((ds, st), ()))
            if n != n_seeds:
                problems.append(f"{ds}/{st}: {n} runs, expected {n_seeds}")
    return problems


def count_check(api, path: str, n_seeds: int) -> list[str]:
    """Fast check: the server counts the finished author_arch runs per dataset (no run is downloaded).

    Uses exactly the filter of the report's run sets, so it also proves config.dataset_id and
    config.architecture are present on W&B (an empty chart would otherwise go unnoticed).
    """
    problems = []
    for ds in DATASETS:
        flt = {"$and": [{"state": "finished"}, {"tags": {"$in": ["author_arch"]}}, {"config.dataset_id": ds},
                        {"config.architecture": "author_tuned"}]}
        n = len(api.runs(path, filters=flt, per_page=1))
        print(f"  {ds:26s} {n}")
        if n != len(STRATEGIES) * n_seeds:
            problems.append(f"{ds}: {n} finished runs, expected {len(STRATEGIES) * n_seeds}")
    return problems


def runset_filter(dataset: str) -> str:
    return f"Config('dataset_id') = '{dataset}' and Config('architecture') = 'author_tuned' and State = 'finished'"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None, help="W&B entity (default: the API key's default entity)")
    ap.add_argument("--title", default=None, help="default: the built-in title; an update keeps the report's title unless given")
    ap.add_argument("--description", default=DESCRIPTION)
    ap.add_argument("--seeds", type=int, default=30, help="runs expected per (dataset, strategy)")
    ap.add_argument("--update-url", default=None, help="edit this existing report in place instead of creating one")
    ap.add_argument("--verify-values", action="store_true",
                    help="slow (~15 min): download every run and compare test_accuracy with the local metrics.json")
    ap.add_argument("--dry-run", action="store_true", help="check only; create nothing")
    a = ap.parse_args()

    explicit_title = a.title is not None
    a.title = a.title or TITLE
    sys.stdout.reconfigure(encoding="utf-8")
    setup_auth()
    import wandb

    api = wandb.Api(timeout=60)
    entity = a.entity or api.default_entity
    path = f"{entity}/{a.project}"
    print(f"Entity: {entity}  Project: {a.project}")
    if a.verify_values:
        runs = fetch_author_arch(api, path)
        problems = verify(runs, a.seeds)
        print(f"author_arch runs: {len(runs)}")
    else:
        problems = count_check(api, path, a.seeds)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join("  " + p for p in problems[:25]))
        sys.exit("Aborting: nothing was created.")
    print("Run counts match" + (" and test_accuracy equals the local metrics.json." if a.verify_values else "."))
    if a.dry_run:
        return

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

    blocks = [
        wr.H1(text=a.title),
        wr.P(text="Test accuracy of the group's training pipeline when only the network architecture is replaced by "
                  "the authors' tuned architecture. Everything else stays the group's own: data splits, training "
                  "order, optimiser, loss, curriculum and self-paced settings."),
        wr.H2(text="Strategies"),
        wr.UnorderedList(items=[
            "No Curriculum (no_curriculum): baseline trained on all samples.",
            "DDCL-Density (ddcl_density) and DDCL-Point (ddcl_point): curriculum learning with the density-based "
            "and the point-based variant.",
            "Self-Paced (self_paced): self-paced learning baseline.",
            "SP DDCL-Density (sp_ddcl_density) and SP DDCL-Point (sp_ddcl_point): self-paced learning combined "
            "with the density-based and the point-based variant.",
        ]),
        wr.H2(text="Test accuracy per dataset"),
        wr.P(text="Each box plot shows the test accuracy (fraction) of every strategy over all seeds. The run table "
                  "under each chart lists the source runs; click a run name to open it."),
    ]
    for ds in DATASETS:
        blocks.append(wr.H3(text=LABEL[ds]))
        blocks.append(wr.PanelGrid(
            runsets=[wr.Runset(entity=entity, project=a.project, name=f"{LABEL[ds]} – author architecture",
                               filters=runset_filter(ds), groupby=["config.strategy"])],
            panels=[BoxPlot(title=f"Test accuracy on {LABEL[ds]}", metrics=["test_accuracy"],
                            groupby=wr.Config("strategy"), title_x="Test accuracy",
                            layout=wr.Layout(x=0, y=0, w=24, h=8))],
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
