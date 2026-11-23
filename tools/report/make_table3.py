"""Build a Table 3 style summary (Dynamic DDCL, Information Sciences 702 (2025) 121924).

For every dataset, three rows:
  1. the best stand-alone model (highest mean test accuracy over seeds),
  2. Standard Ensemble (NN + SVM),
  3. DDCL Ensemble (6 strategies).

Columns: Worst %, Best %, Average ±sigma (sample std, ddof=1), all over the seeds in the config.
Unlike the paper (single run, "n/a"), the ensembles here are evaluated over many seeds, so
their Worst/Best are real values.

Inputs (written by tools/run/run_ensemble.py):
  <ensemble-dir>/members/<dataset>_<strategy>_s<seed>/metrics.json   -> test_accuracy  (stand-alone models)
  <ensemble-dir>/<dataset>_<ensemble>_s<seed>/metrics.json           -> metrics.accuracy (ensembles)

Usage:
  python tools/report/make_table3.py
  python tools/report/make_table3.py --config configs/ensemble.yaml --out reports/ensemble_table3.md
  python tools/report/make_table3.py --include-no-curriculum     # let the baseline compete for "best single"
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from dddcl.runner import load_yaml_or_json_config

DATASET_LABELS = {
    "breast_cancer_diagnostic": "Breast Cancer Wisconsin (Diagnostic)",
    "cancer": "Cancer",
    "haberman": "Haberman's Survival",
    "liver": "Liver Disorder",
    "pima": "Pima Indians Diabetes",
    "new_thyroid": "New-Thyroid",
    "banknote": "Banknote",
}

# Stand-alone models, in the order used by the paper. No Curriculum is the baseline, not a DDCL model.
SINGLE_LABELS = {
    "no_curriculum": "No Curriculum",
    "ddcl_density": "DDCL-Density",
    "ddcl_point": "DDCL-Point",
    "self_paced": "Self-Paced",
    "sp_ddcl_density": "SP DDCL-Density",
    "sp_ddcl_point": "SP DDCL-Point",
}

ENSEMBLE_LABELS = [
    ("standard_nn_svm", "Standard Ensemble"),
    ("ddcl_6strategy", "DDCL Ensemble"),
]


def read_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def collect(paths: list[Path], getter) -> list[float]:
    values = []
    for p in paths:
        data = read_json(p)
        if data is not None:
            values.append(float(getter(data)))
    return values


def summarize(acc: list[float]) -> dict:
    pct = np.array(acc) * 100.0
    return {
        "n": len(pct),
        "worst": float(pct.min()),
        "best": float(pct.max()),
        "mean": float(pct.mean()),
        "std": float(pct.std(ddof=1)) if len(pct) > 1 else 0.0,
    }


def build_rows(
    ens_dir: Path,
    datasets: list[str],
    seeds: list[int],
    strategies: list[str],
) -> list[dict]:
    rows = []
    for d in datasets:
        candidates = {}
        for s in strategies:
            paths = [ens_dir / "members" / f"{d}_{s}_s{seed}" / "metrics.json" for seed in seeds]
            acc = collect(paths, lambda m: m["test_accuracy"])
            if acc:
                candidates[s] = summarize(acc)
        if not candidates:
            print(f"[!] No single-model results for '{d}' in {ens_dir / 'members'}; skipped.", file=sys.stderr)
            continue
        # Ties (equal means, up to float noise) keep the first strategy in the paper's order.
        best_s = max(candidates, key=lambda k: round(candidates[k]["mean"], 6))

        dataset_rows = [{"scenario": SINGLE_LABELS[best_s], **candidates[best_s]}]
        for key, label in ENSEMBLE_LABELS:
            paths = [ens_dir / f"{d}_{key}_s{seed}" / "metrics.json" for seed in seeds]
            acc = collect(paths, lambda m: m["metrics"]["accuracy"])
            if not acc:
                print(f"[!] No '{key}' results for '{d}' in {ens_dir}; skipped dataset.", file=sys.stderr)
                dataset_rows = []
                break
            dataset_rows.append({"scenario": label, **summarize(acc)})
        if not dataset_rows:
            continue

        for r in dataset_rows:
            if r["n"] != len(seeds):
                print(f"[!] {d} / {r['scenario']}: {r['n']}/{len(seeds)} seeds found.", file=sys.stderr)
        top = max(r["mean"] for r in dataset_rows)
        winners = [r for r in dataset_rows if abs(r["mean"] - top) < 1e-9]
        for r in dataset_rows:
            r["bold"] = len(winners) == 1 and r is winners[0]
            r["dataset"] = DATASET_LABELS.get(d, d)
        rows.extend(dataset_rows)
    return rows


def to_markdown(rows: list[dict], n_seeds: int, epochs: int | None) -> str:
    def cell(text: str, bold: bool) -> str:
        return f"**{text}**" if bold else text

    lines = [
        "**Table 3.** Ensemble classification results comparing stand-alone DDCL, Standard Ensemble and DDCL Ensemble "
        f"(test accuracy over {n_seeds} seeds" + (f", {epochs} epochs/network" if epochs else "") + "). "
        "Per dataset: best stand-alone model, Standard Ensemble, DDCL Ensemble. Bold = highest average (unique).",
        "",
        "| Dataset | Test Scenario | Worst % | Best % | Average ±σ |",
        "|---|---|---:|---:|---:|",
    ]
    last = None
    for r in rows:
        name = r["dataset"] if r["dataset"] != last else ""
        last = r["dataset"]
        b = r["bold"]
        average = "{:.3f} ±{:.3f}".format(r["mean"], r["std"])
        lines.append(
            "| {} | {} | {:.3f} | {:.3f} | {} |".format(
                name, cell(r["scenario"], b), r["worst"], r["best"], cell(average, b)
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Table 3 style ensemble comparison")
    parser.add_argument("--config", type=Path, default=Path("configs/ensemble.yaml"), help="Ensemble config (datasets, seeds, runs_dir)")
    parser.add_argument("--ensemble-dir", type=Path, default=None, help="Results directory (default: runs_dir from the config)")
    parser.add_argument("--out", type=Path, default=Path("reports/ensemble_table3.md"), help="Markdown output file")
    parser.add_argument("--include-no-curriculum", action="store_true", help="Allow No Curriculum as the best single model")
    args = parser.parse_args()

    cfg = load_yaml_or_json_config(args.config)
    ens_dir = args.ensemble_dir or Path(cfg.get("runs_dir", "outputs/ensemble"))
    datasets = cfg.get("datasets", [])
    seeds = cfg.get("seeds", list(range(30)))
    strategies = [s for s in SINGLE_LABELS if args.include_no_curriculum or s != "no_curriculum"]

    rows = build_rows(ens_dir, datasets, seeds, strategies)
    if not rows:
        sys.exit(f"[-] No results found under {ens_dir}")

    md = to_markdown(rows, n_seeds=len(seeds), epochs=cfg.get("epochs"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    print(f"[+] Saved to {args.out}")


if __name__ == "__main__":
    main()
