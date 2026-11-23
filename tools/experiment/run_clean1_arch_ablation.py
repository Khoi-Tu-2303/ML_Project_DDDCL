"""Clean1: which property of the authors' network makes the training loss fluctuate? (one factor at a time)

Same pipeline, splits, shuffled order, Adam 1e-3, 200 epochs, SPL settings as outputs/single_model; ONLY the model
changes. Control runs already exist: outputs/single_model (64-32, ReLU) and outputs/runs_author_arch
(384-160-240-16-16, R-T-T-R-R, dropout 0.1 before the output).

Variants (hidden units / activations / dropout before output):
  relu         384-160-240-16-16   R-R-R-R-R   0.1    activation: tanh -> ReLU
  nodrop       384-160-240-16-16   R-T-T-R-R   0.0    dropout removed
  relu_nodrop  384-160-240-16-16   R-R-R-R-R   0.0    both removed
  small        96-40-60-16-16      R-T-T-R-R   0.1    first three widths / 4  (23 637 parameters)
  tanh6432     64-32               T-T         0.0    tanh on the group's small network

Usage (from ML_Project_DDDCL/):
  python tools/experiment/run_clean1_arch_ablation.py <variant> [--strategies s1 s2 ...] [--seeds 30]
Results: outputs/gap_analysis/clean1_arch_ablation/<variant>/clean1_<strategy>_s<seed>_abl_<variant>/ (trace.jsonl, metrics.json).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

VARIANTS = {
    "relu": ([(384, "relu"), (160, "relu"), (240, "relu"), (16, "relu"), (16, "relu")], 0.1),
    "nodrop": ([(384, "relu"), (160, "tanh"), (240, "tanh"), (16, "relu"), (16, "relu")], 0.0),
    "relu_nodrop": ([(384, "relu"), (160, "relu"), (240, "relu"), (16, "relu"), (16, "relu")], 0.0),
    "small": ([(96, "relu"), (40, "tanh"), (60, "tanh"), (16, "relu"), (16, "relu")], 0.1),
    "tanh6432": ([(64, "tanh"), (32, "tanh")], 0.0),
}

if len(sys.argv) < 2 or sys.argv[1] not in VARIANTS:
    sys.exit(f"first argument must be one of {sorted(VARIANTS)}")
variant = sys.argv.pop(1)

import run_author_arch as A  # noqa: E402  (chdir to the project root, installs nothing until main())

layers, dropout = VARIANTS[variant]
A.AUTHOR_ARCH["clean1"] = {"layers": layers, "dropout": dropout}
A.RUN_SUFFIX = f"_abl_{variant}"
out_dir = Path("outputs") / "gap_analysis" / "clean1_arch_ablation" / variant
sys.argv += ["--dataset", "clean1", "--out-dir", str(out_dir), "--wandb-mode", "disabled"]
A.main()

(A.ROOT / out_dir / "architecture_clean1.json").write_text(json.dumps({
    "dataset": "clean1", "variant": variant, "layers": [list(x) for x in layers], "dropout_before_output": dropout,
    "note": "architecture ablation of the authors' Clean1 network; see tools/experiment/run_clean1_arch_ablation.py",
}, indent=2), encoding="utf-8")
