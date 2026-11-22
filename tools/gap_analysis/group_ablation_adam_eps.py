"""Run group_ablation.py with a different Adam epsilon (everything else unchanged).

PyTorch's Adam default is eps=1e-8; Keras' default is eps=1e-7. This wrapper patches torch.optim.Adam
in this process only, then executes group_ablation.py with the remaining arguments.

Usage: python group_ablation_adam_eps.py <eps> <scratch> <dataset_id> <strategy> <arch> <epochs> <seed_from> <seed_to>
"""
import functools
import runpy
import sys
from pathlib import Path

import torch

eps = float(sys.argv[1])
_Adam = torch.optim.Adam
torch.optim.Adam = functools.partial(_Adam, eps=eps)
sys.argv = [str(Path(__file__).with_name("group_ablation.py"))] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
