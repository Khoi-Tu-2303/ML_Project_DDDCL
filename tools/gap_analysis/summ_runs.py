"""Summarise every metrics.json under the given output folders (read-only)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(r"c:\Users\dnhup\Work\Courses\HK5\ML\ML_Project_DDDCL\outputs")
dirs = ["runs_final", "runs_final_class_blocks", "runs_final_class_blocks_author_arch", "runs_best_vs_final",
        "runs_best_vs_final_author_arch", "runs_spl_easy_shuffle", "runs_ablation_droplast_smote",
        "quick_analysis"]
rows = []
for d in dirs:
    for m in (OUT / d).rglob("metrics.json"):
        try:
            j = json.loads(m.read_text(encoding="utf-8"))
        except Exception:
            continue
        rc = {}
        if (m.parent / "resolved_config.json").exists():
            try:
                rc = json.loads((m.parent / "resolved_config.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        rel = m.parent.relative_to(OUT)
        variant = "/".join(rel.parts[:-1])
        rows.append(dict(variant=variant, ds=j.get("dataset_id"), strat=j.get("strategy"), seed=j.get("seed"),
                         acc=100 * j["test_accuracy"], best_acc=100 * j["best_test_accuracy"] if "best_test_accuracy" in j else np.nan,
                         epochs=rc.get("epochs", j.get("final_epoch")), order=rc.get("train_order", j.get("train_order", "split")),
                         drop_last=j.get("drop_last"), smote=j.get("smote"), n_syn=j.get("n_synthetic")))
R = pd.DataFrame(rows)
R.to_csv(Path(sys.argv[1]) / "all_runs.csv", index=False)
g = R.groupby(["variant", "ds", "strat", "epochs", "order"], dropna=False).agg(
    n=("acc", "size"), acc=("acc", "mean"), sd=("acc", lambda x: x.std(ddof=0)), best=("best_acc", "mean")).reset_index()
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(g.round(2).to_string(index=False))
