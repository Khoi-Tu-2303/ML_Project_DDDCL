"""Upload W1 SPL Critique runs and publish the W&B Report on dnphat/dynamic-ddcl.

Matches the plain, factual report style of tools/report/wandb_spl_author_report.py
and tools/report/wandb_class_order_report.py.

Usage (run with .venv-wandb which has modern wandb + wandb-workspaces):
    .venv-wandb/Scripts/python.exe tools/report/wandb_w1_spl_report.py --dry-run
    .venv-wandb/Scripts/python.exe tools/report/wandb_w1_spl_report.py --upload-runs
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "wandb"))
from sync_wandb import read_env_key  # noqa: E402

os.environ.setdefault("WANDB_REPORT_API_ENABLE_V2", "True")

TITLE = "W1 Self-Paced Learning Critique: Order Invariance and Fixed Threshold Behavior"
DESCRIPTION = (
    "Empirical demonstration of two properties of Algorithm 2 in Dynamic DDCL: "
    "invariance of model weights to input batch order across thresholds in TN1 and TN2, "
    "and dependence of fixed loss thresholds 0.4 and 0.6 on label noise and class count in TN3 and TN4. "
    "All source runs are logged in this project under the demonstration and w1_spl_critique tags."
)


def setup_auth() -> None:
    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_SILENT"] = "true"
    if not os.environ.get("WANDB_API_KEY"):
        key = read_env_key(ROOT / ".env")
        if key:
            os.environ["WANDB_API_KEY"] = key


def _short_run_dir(offline_root: Path, run_id: str) -> Path:
    """Short 8-char hash dir to stay safely under Windows MAX_PATH (260 chars)."""
    return offline_root / hashlib.md5(run_id.encode("utf-8")).hexdigest()[:8]


def _write_offline_wandb(rec_path: Path, project: str, offline_root: Path) -> Path | None:
    """Convert one saved run_record JSON into an offline W&B run file."""
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_SILENT"] = "true"
    import wandb

    data = json.loads(rec_path.read_text(encoding="utf-8"))
    run_id = data["run_id"]
    run_dir = _short_run_dir(offline_root, run_id)
    legacy_dir = offline_root / run_id
    if legacy_dir.is_dir() and not run_dir.exists():
        try:
            legacy_dir.rename(run_dir)
        except OSError:
            pass
    existing = list(run_dir.glob("wandb/offline-run-*/*.wandb"))
    if existing:
        return existing[0]
    run_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=project,
        id=run_id,
        name=run_id,
        dir=str(run_dir),
        tags=data["tags"],
        config=data["config"],
        mode="offline",
        reinit="finish_previous",
    )
    for row in data.get("history", []):
        run.log(row)
    for k, v in data.get("summary", {}).items():
        run.summary[k] = v
    run.finish()
    files = list(run_dir.glob("wandb/offline-run-*/*.wandb"))
    return files[0] if files else None


def _write_offline_worker(task: tuple[str, str, str]) -> str | None:
    rec_path_s, project, offline_root_s = task
    wf = _write_offline_wandb(Path(rec_path_s), project=project, offline_root=Path(offline_root_s))
    return str(wf) if wf is not None else None


def upload_run_records(
    records_root: Path,
    offline_root: Path,
    project: str,
    entity: str | None,
    experiments: list[str],
    batch_size: int = 50,
    build_workers: int = 4,
    sync_workers: int = 4,
) -> tuple[int, int]:
    """Convert run records to offline .wandb bundles (skipping already-remote runs) and sync in batches."""
    import wandb

    api = wandb.Api(timeout=60)
    owner = entity or api.default_entity
    existing_ids = {
        r.id
        for r in api.runs(f"{owner}/{project}", filters={"tags": {"$in": ["w1_spl_critique"]}})
        if r.state == "finished"
    }
    print(f"[*] Existing finished w1_spl_critique runs on W&B: {len(existing_ids)}", flush=True)

    rec_files: list[Path] = []
    for exp in experiments:
        exp_dir = records_root / exp
        if exp_dir.is_dir():
            rec_files.extend(sorted(exp_dir.glob("*.json")))

    pending_recs = [p for p in rec_files if p.stem not in existing_ids]
    print(f"[*] Total local run records: {len(rec_files)} | Pending upload: {len(pending_recs)}", flush=True)
    if not pending_recs:
        return len(existing_ids), 0

    t0 = time.time()
    wandb_files: list[Path] = []
    tasks = [(str(p), project, str(offline_root)) for p in pending_recs]
    if build_workers <= 1 or len(tasks) <= 4:
        for idx, t in enumerate(tasks, 1):
            wf_s = _write_offline_worker(t)
            if wf_s:
                wf = Path(wf_s)
                if not wf.with_suffix(".wandb.synced").exists():
                    wandb_files.append(wf)
            if idx % 50 == 0 or idx == len(tasks):
                print(f"    Prepared offline bundles: {idx}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=build_workers) as pool:
            futs = [pool.submit(_write_offline_worker, t) for t in tasks]
            for fut in as_completed(futs):
                wf_s = fut.result()
                done += 1
                if wf_s:
                    wf = Path(wf_s)
                    if not wf.with_suffix(".wandb.synced").exists():
                        wandb_files.append(wf)
                if done % 50 == 0 or done == len(tasks):
                    print(f"    Prepared offline bundles: {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    if not wandb_files:
        return len(existing_ids), 0

    env = dict(os.environ)
    env["WANDB_MODE"] = "online"
    chunks = [wandb_files[i:i + batch_size] for i in range(0, len(wandb_files), batch_size)]
    print(f"[*] Syncing {len(wandb_files)} offline run(s) in {len(chunks)} batch(es)...", flush=True)

    def _sync_chunk(chunk: list[Path]) -> tuple[int, str]:
        cmd = [sys.executable, "-m", "wandb", "sync", "--project", project]
        if entity:
            cmd += ["--entity", entity]
        cmd += [str(p.parent) for p in chunk]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        err_tail = (proc.stderr or proc.stdout or "").strip()[-240:]
        return proc.returncode, err_tail

    with ThreadPoolExecutor(max_workers=max(1, sync_workers)) as ex:
        futs = [ex.submit(_sync_chunk, c) for c in chunks]
        for i, fut in enumerate(as_completed(futs), 1):
            rc, err_tail = fut.result()
            if rc != 0:
                print(f"    [!] Sync batch {i}/{len(chunks)} rc={rc}: {err_tail}", flush=True)
            else:
                print(f"    Synced batch {i}/{len(chunks)} (rc={rc})", flush=True)

    synced = sum(1 for wf in wandb_files if wf.with_suffix(".wandb.synced").exists())
    print(f"[+] Synced {synced}/{len(wandb_files)} runs to {owner}/{project} in {time.time() - t0:.1f}s", flush=True)
    return synced, len(wandb_files) - synced


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload W1 runs and publish W&B Report.")
    ap.add_argument("--project", default="dynamic-ddcl")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "w1_spl_critique")
    ap.add_argument("--upload-runs", action="store_true", help="Upload per-run records before creating the report.")
    ap.add_argument("--upload-experiments", nargs="+", default=["tn1", "tn1b", "tn2", "tn3", "tn4a", "tn4b"])
    ap.add_argument("--title", default=TITLE)
    ap.add_argument("--update-url", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    summary_path = args.out_dir / "summary_tables.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fig_dir = args.out_dir / "figures"

    for key in ("R1", "R1b", "R2", "R3_TN3", "R3_TN4a", "R3_TN4b"):
        if key in summary:
            print(f"\n=== {key} ===")
            print(pd.DataFrame(summary[key]).to_string(index=False))

    if args.dry_run:
        return 0

    setup_auth()
    import wandb

    if args.upload_runs:
        upload_run_records(
            records_root=args.out_dir / "run_records",
            offline_root=args.out_dir / "wandb_offline",
            project=args.project,
            entity=args.entity,
            experiments=args.upload_experiments,
        )

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:
        commit = "unknown"

    prov = {
        "experiment": "W1_SUMMARY",
        "script": "tools/report/wandb_w1_spl_report.py",
        "git_commit": commit,
        "source_tags": ["demonstration", "w1_spl_critique"],
    }

    with wandb.init(
        entity=args.entity,
        project=args.project,
        job_type="report-table",
        id="w1-spl-critique-summary",
        name="w1-spl-critique-summary",
        tags=["demonstration", "w1_spl_critique", "summary"],
        config=prov,
        resume="allow",
    ) as run:
        log_payload: dict = {}
        for key in ("R1", "R1b", "R2", "R3_TN3", "R3_TN4a", "R3_TN4b"):
            if key in summary and summary[key]:
                df = pd.DataFrame(summary[key])
                log_payload[f"w1_{key.lower()}"] = wandb.Table(dataframe=df)
        for png in sorted(fig_dir.glob("*.png")):
            log_payload[f"fig_{png.stem}"] = wandb.Image(str(png))
        run.log(log_payload)
        entity = run.entity
        summary_run_url = run.url

    print(f"[+] Summary run URL: {summary_run_url}", flush=True)

    import wandb_workspaces.reports.v2 as wr

    def rs(name: str, exp_tag: str, groupby: list[str] | None = None):
        return wr.Runset(
            entity=entity,
            project=args.project,
            name=name,
            filters=f"Config('experiment') = '{exp_tag}' and State = 'finished'",
            groupby=groupby or [],
        )

    blocks = [
        wr.H1(text=args.title),
        wr.P(
            text="This report documents four experiments evaluating the self-paced step of Dynamic DDCL "
            "Algorithm 2. Every experiment runs deterministically in float64 on CPU with cross-entropy loss, "
            "dropout disabled and no shuffling. All source runs carry the demonstration and w1_spl_critique tags."
        ),
        wr.H2(text="What is evaluated"),
        wr.UnorderedList(items=[
            "TN1: Order invariance on Pima, Haberman and Banknote across fixed thresholds 0.2 to 1.0 and the "
            "scheduled threshold 0.4 to 0.6. Conditions B and C reverse or shuffle batch order while keeping "
            "batch contents fixed; D re-partitions samples at random; E1 and E2 remove sorting by loss.",
            "TN1b: Rank divergence after 10-epoch warm-up on Pima, Haberman, Banknote, Clean1 and New-Thyroid "
            "for DDCL-Density and DDCL-Point, measuring Spearman correlation and pairwise inversion rate between "
            "true Static DDCL batch order and SPL loss-sorted order on the easy set E.",
            "TN2: Downstream test accuracy, macro-F1 and optimizer steps for A, D, E1 and E2 over 30 seeds "
            "on Pima and Haberman with shared splits and post-warmup checkpoints.",
            "TN3: Synthetic 20-dimensional binary classification with symmetric label noise rho from 0.0 to 0.4, "
            "measuring the share of train and held-out batches below 0.4 and 0.6 against the Bayes-optimal floor.",
            "TN4a and TN4b: Synthetic K-class classification for K in 2, 3, 10 and 26 with fixed sample count "
            "and backbone, measuring initial loss against ln K, first accepted epoch, and cold-start behavior "
            "under two definitions of train on an empty easy set.",
        ]),
        wr.H2(text="TN1: Batch order invariance"),
        wr.P(
            text="Maximum weight difference across all epochs and seeds relative to condition A. "
            "Condition B reverses batch order, C shuffles batch order, D re-partitions samples into random batches, "
            "and E2 versus E1 reverses batch order with loss sorting removed. "
            "Every valid threshold confirms zero weight difference for B and C while D and E2 versus E1 diverge."
        ),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r1"),
        wr.PanelGrid(
            runsets=[rs("TN1 runs", "TN1", groupby=["config.condition"])],
            panels=[
                wr.BarPlot(
                    title="TN1 maximum weight difference vs condition A",
                    metrics=["max_weight_diff_vs_A"],
                    orientation="v",
                    groupby_aggfunc="max",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.BarPlot(
                    title="TN1 mean accepted batch ratio",
                    metrics=["mean_accepted_ratio"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.H2(text="TN1b: Easy-batch order divergence after 10-epoch warm-up"),
        wr.P(
            text="After 10 warm-up epochs in true Static DDCL order, Algorithm 2 filters easy batches with loss "
            "below lambda and re-sorts them by ascending batch loss. This section measures how far that "
            "loss-sorted order diverges from true Static DDCL order across five real datasets and both DDCL strategies."
        ),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r1b"),
        wr.PanelGrid(
            runsets=[rs("TN1b runs", "TN1b", groupby=["config.dataset_id", "config.strategy"])],
            panels=[
                wr.BarPlot(
                    title="TN1b mean Spearman correlation on easy set E after 10-epoch warm-up",
                    metrics=["mean_spearman_E"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.BarPlot(
                    title="TN1b mean pairwise inversion rate on easy set E",
                    metrics=["mean_inversion_rate_E"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.H2(text="TN2: Downstream performance across 30 seeds"),
        wr.P(
            text="Paired comparison of condition D with random batch composition and conditions E1 and E2 "
            "with loss sorting removed against condition A over 30 seeds on Pima and Haberman."
        ),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r2"),
        wr.PanelGrid(
            runsets=[rs("TN2 runs", "TN2", groupby=["config.dataset_id", "config.condition"])],
            panels=[
                wr.BarPlot(
                    title="TN2 test accuracy by dataset and condition",
                    metrics=["test_accuracy"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    groupby_rangefunc="stddev",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.BarPlot(
                    title="TN2 total optimizer steps",
                    metrics=["total_optimizer_steps"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    groupby_rangefunc="stddev",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.H2(text="TN3: Label noise floor versus fixed thresholds"),
        wr.P(
            text="Share of train and held-out batches below 0.4 and 0.6 across noise levels rho from 0.0 to 0.4, "
            "compared against the analytical Bayes-optimal acceptance curve."
        ),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r3_tn3"),
        wr.PanelGrid(
            runsets=[rs("TN3 runs", "TN3", groupby=["config.rho"])],
            panels=[
                wr.LinePlot(
                    title="TN3 held-out acceptance rate at lambda = 0.6 over epochs",
                    x="epoch",
                    y=["eval_accept_06"],
                    title_x="Epoch",
                    title_y="Accepted batch ratio",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.LinePlot(
                    title="TN3 held-out acceptance rate at lambda = 0.4 over epochs",
                    x="epoch",
                    y=["eval_accept_04"],
                    title_x="Epoch",
                    title_y="Accepted batch ratio",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.H2(text="TN4: Class count K and cold-start behavior"),
        wr.P(
            text="Initial cross-entropy loss scales with ln K and exceeds 0.6 for every K from 2 to 26. "
            "Under literal Algorithm 2 without warm-up, no_update stalls with zero steps while return_zero "
            "falls back to training all hard batches."
        ),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r3_tn4a"),
        wr.WeaveBlockSummaryTable(entity=entity, project=args.project, table_name="w1_r3_tn4b"),
        wr.PanelGrid(
            runsets=[rs("TN4a runs", "TN4a", groupby=["config.k_classes"])],
            panels=[
                wr.LinePlot(
                    title="TN4a held-out acceptance rate at lambda = 0.6 over epochs",
                    x="epoch",
                    y=["eval_accept_06"],
                    title_x="Epoch",
                    title_y="Accepted batch ratio",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.BarPlot(
                    title="TN4a initial mean batch loss by K",
                    metrics=["init_mean_batch_loss"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.PanelGrid(
            runsets=[rs("TN4b runs", "TN4b", groupby=["config.k_classes", "config.empty_easy_policy"])],
            panels=[
                wr.BarPlot(
                    title="TN4b total optimizer steps under no_update vs return_zero",
                    metrics=["total_optimizer_steps"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=0, y=0, w=12, h=8),
                ),
                wr.BarPlot(
                    title="TN4b held-out accuracy under no_update vs return_zero",
                    metrics=["eval_accuracy"],
                    orientation="v",
                    groupby_aggfunc="mean",
                    layout=wr.Layout(x=12, y=0, w=12, h=8),
                ),
            ],
        ),
        wr.H2(text="Poster figures"),
        wr.P(
            text="High-resolution summary figures generated from the same experiment tables and logged to the summary run."
        ),
        wr.PanelGrid(
            runsets=[rs("Summary run", "W1_SUMMARY")],
            panels=[
                wr.MediaBrowser(
                    title="W1 poster figures F1 to F4",
                    num_columns=2,
                    media_keys=[f"fig_{p.stem}" for p in sorted(fig_dir.glob("*.png"))],
                    layout=wr.Layout(x=0, y=0, w=24, h=14),
                ),
            ],
        ),
    ]

    if args.update_url:
        report = wr.Report.from_url(args.update_url)
        report.description = DESCRIPTION
        report.blocks = blocks
        report.save()
    else:
        report = wr.Report(
            entity=entity,
            project=args.project,
            title=args.title,
            description=DESCRIPTION,
            blocks=blocks,
        )
        report.save()
    print("\nReport:", report.url.replace("\\", "/"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
