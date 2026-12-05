"""Core deterministic float64 engine for W1 (Self-Paced Learning Critique: TN1-TN4).

Reuses the group's independent dddcl modules for dataset loading, stratified splitting,
scaling, DDCL geometry/partition/scoring, and classification metrics. Adds exact float64
Algorithm 2 execution, in-memory checkpoint snapshotting, Kendall tau computation, and
deterministic synthetic data generators for TN3 and TN4.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binom, kendalltau, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import partition_by_class
from dddcl.curriculum.scoring import create_curriculum
from dddcl.data.hf import load_dataset_from_hf
from dddcl.data.preprocess import ProcessedSplit, prepare_processed_split
from dddcl.data.splits import get_or_create_split, resolve_split_spec
from dddcl.metrics import compute_classification_metrics
from dddcl.models.mlp import create_mlp_model
from dddcl.training.pace import update_lambda


@dataclass(frozen=True)
class F64Batch:
    """Single mini-batch stored in float64 with its original DDCL rank."""

    batch_id: int
    ddcl_rank: int
    sample_ids: list[str]
    X: torch.Tensor  # float64, shape (B, d)
    y: torch.Tensor  # int64, shape (B,)


@dataclass(frozen=True)
class Alg2EpochResult:
    """Per-epoch observables from one step of Algorithm 2."""

    epoch: int
    lambda_val: float
    n_batches: int
    n_easy: int
    n_hard: int
    accepted_ratio: float
    reintroduced_hard: bool
    empty_easy_triggered: bool
    optimizer_steps: int
    mean_loss_before: float
    pass1_eval_loss: float
    kendall_tau: float | None


def set_full_determinism(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch CPU RNGs and enable deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def compute_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    is_binary: bool,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact natural-log cross-entropy supporting both float32 and float64 logits."""
    if is_binary:
        targets_f = targets.to(dtype=logits.dtype).view(-1, 1)
        loss = F.binary_cross_entropy_with_logits(logits, targets_f, reduction=reduction)
        return loss.view(-1) if reduction == "none" else loss
    return F.cross_entropy(logits, targets.long().view(-1), reduction=reduction)


def create_f64_mlp(
    input_dim: int,
    num_classes: int,
    hidden_dims: Sequence[int],
    activation: str = "relu",
    seed: int = 0,
    force_multiclass_head: bool = False,
) -> nn.Module:
    """Create a deterministic float64 MLP with dropout disabled.

    When ``force_multiclass_head`` is True (used in TN4), even K=2 uses a K-logit
    linear head with CrossEntropyLoss so the architecture family stays identical
    across K in {2, 3, 10, 26}.
    """
    if not force_multiclass_head:
        model = create_mlp_model(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout_rate=0.0,
            activation=activation,
            seed=seed,
        )
        return model.double()

    class UniformHeadMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.num_classes = num_classes
            self.is_binary = False
            self.output_dim = num_classes
            layers: list[nn.Module] = []
            prev = input_dim
            act_cls = nn.ReLU if activation.lower() == "relu" else nn.Tanh
            for h in hidden_dims:
                layers.append(nn.Linear(prev, int(h)))
                layers.append(act_cls())
                prev = int(h)
            layers.append(nn.Linear(prev, num_classes))
            self.network = nn.Sequential(*layers)

            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    if mod.out_features == num_classes:
                        bound = math.sqrt(6.0 / (mod.in_features + mod.out_features))
                        mod.weight.data.uniform_(-bound, bound, generator=gen)
                    else:
                        std = math.sqrt(2.0 / mod.in_features)
                        mod.weight.data.normal_(0.0, std, generator=gen)
                    mod.bias.data.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x)

    return UniformHeadMLP().double()


def snapshot_training_state(model: nn.Module, optimizer: optim.Optimizer) -> dict[str, Any]:
    """Deep-copy model weights, optimizer state, and all RNG states in memory."""
    return {
        "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "torch_rng": torch.get_rng_state().clone(),
        "numpy_rng": copy.deepcopy(np.random.get_state()),
        "python_rng": copy.deepcopy(random.getstate()),
    }


def restore_training_state(
    model: nn.Module,
    optimizer: optim.Optimizer,
    snap: dict[str, Any],
) -> None:
    """Restore model weights, optimizer state, and all RNG states bit-identically."""
    model.load_state_dict({k: v.clone() for k, v in snap["model"].items()})
    optimizer.load_state_dict(copy.deepcopy(snap["optimizer"]))
    torch.set_rng_state(snap["torch_rng"].clone())
    np.random.set_state(copy.deepcopy(snap["numpy_rng"]))
    random.setstate(copy.deepcopy(snap["python_rng"]))


def compute_batch_order_divergence(ddcl_ranks: Sequence[int]) -> dict[str, float]:
    """Compare true DDCL batch order against the actual SPL training order.

    ``ddcl_ranks`` lists each trained batch's original Static DDCL batch index
    in the exact order Algorithm 2 trains them (ascending by batch loss).
    """
    m = len(ddcl_ranks)
    if m < 2 or len(set(ddcl_ranks)) < 2:
        return {
            "n_batches": float(m),
            "spearman_rho": float("nan"),
            "kendall_tau": float("nan"),
            "inversion_rate": float("nan"),
            "mean_abs_rank_shift": float("nan"),
        }

    ranks = [int(r) for r in ddcl_ranks]
    spl_pos = list(range(m))
    rho_val, _ = spearmanr(ranks, spl_pos)
    tau_val, _ = kendalltau(ranks, spl_pos)

    inversions = 0
    total_pairs = m * (m - 1) // 2
    for i in range(m):
        ri = ranks[i]
        for j in range(i + 1, m):
            if ri > ranks[j]:
                inversions += 1
    inv_rate = inversions / total_pairs

    # Relative DDCL rank inside this subset (0..m-1) vs SPL position (0..m-1)
    sorted_unique = sorted(ranks)
    ddcl_rel = [sorted_unique.index(r) for r in ranks]
    shift = sum(abs(a - b) for a, b in zip(ddcl_rel, spl_pos)) / (m * (m - 1))

    return {
        "n_batches": float(m),
        "spearman_rho": float("nan") if math.isnan(rho_val) else float(rho_val),
        "kendall_tau": float("nan") if math.isnan(tau_val) else float(tau_val),
        "inversion_rate": float(inv_rate),
        "mean_abs_rank_shift": float(shift),
    }


def max_weight_diff(
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
) -> float:
    """Compute max_i |theta_{a,i} - theta_{b,i}| across every parameter tensor."""
    max_d = 0.0
    for key in state_a:
        diff = float((state_a[key].detach() - state_b[key].detach()).abs().max().item())
        if diff > max_d:
            max_d = diff
    return max_d


def evaluate_batch_losses_f64(
    model: nn.Module,
    batches: Sequence[F64Batch],
) -> list[float]:
    """Evaluate exact mean cross-entropy loss for each batch in eval/no_grad mode."""
    is_binary = bool(getattr(model, "is_binary", False))
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for b in batches:
                logits = model(b.X)
                loss = compute_ce_loss(logits, b.y, is_binary=is_binary, reduction="mean")
                losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    return losses


def evaluate_full_f64(
    model: nn.Module,
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    num_classes: int,
) -> tuple[float, dict[str, Any]]:
    """Compute mean cross-entropy loss and full classification metrics in float64."""
    is_binary = bool(getattr(model, "is_binary", False))
    X_t = X.double() if isinstance(X, torch.Tensor) else torch.from_numpy(np.asarray(X, dtype=np.float64))
    y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y, dtype=np.int64)
    y_t = torch.from_numpy(y_np)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(X_t)
            loss = float(compute_ce_loss(logits, y_t, is_binary=is_binary, reduction="mean").item())
            if is_binary:
                p1 = torch.sigmoid(logits).squeeze(-1).numpy()
                probs = np.column_stack([1.0 - p1, p1])
            else:
                probs = torch.softmax(logits, dim=-1).numpy()
            preds = np.argmax(probs, axis=1)
    finally:
        model.train(was_training)

    metrics = compute_classification_metrics(y_true=y_np, y_pred=preds, num_classes=num_classes)
    return loss, metrics


def make_f64_batches(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: Sequence[str],
    ordered_ids: Sequence[str],
    batch_size: int,
) -> list[F64Batch]:
    """Slice ordered samples into deterministic float64 mini-batches."""
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float64))
    y_t = torch.from_numpy(np.asarray(y, dtype=np.int64))
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}

    batches: list[F64Batch] = []
    for b_idx, start in enumerate(range(0, len(ordered_ids), batch_size)):
        end = min(start + batch_size, len(ordered_ids))
        b_sids = list(ordered_ids[start:end])
        idxs = [id_to_idx[sid] for sid in b_sids]
        batches.append(
            F64Batch(
                batch_id=b_idx,
                ddcl_rank=b_idx,
                sample_ids=b_sids,
                X=X_t[idxs].clone(),
                y=y_t[idxs].clone(),
            )
        )
    return batches


def build_condition_batches(
    base_ddcl_batches: Sequence[F64Batch],
    X_scaled: np.ndarray,
    y_train: np.ndarray,
    train_ids: Sequence[str],
    condition: str,
    batch_size: int,
    seed: int,
) -> list[F64Batch]:
    """Construct the input batch list for conditions A, A_prime, B, C, D, E1, E2."""
    if condition in ("A", "A_prime", "E1"):
        return list(base_ddcl_batches)
    if condition in ("B", "E2"):
        return list(reversed(base_ddcl_batches))
    if condition == "C":
        rng = np.random.RandomState(seed + 10_000)
        perm = rng.permutation(len(base_ddcl_batches))
        # Ensure C is a non-trivial permutation when possible
        if len(base_ddcl_batches) > 1 and np.array_equal(perm, np.arange(len(base_ddcl_batches))):
            perm = np.roll(perm, 1)
        return [base_ddcl_batches[int(i)] for i in perm]
    if condition == "D":
        rng = np.random.RandomState(seed + 20_000)
        perm = rng.permutation(len(train_ids))
        reordered_ids = [train_ids[int(i)] for i in perm]
        return make_f64_batches(X_scaled, y_train, train_ids, reordered_ids, batch_size)
    raise ValueError(f"Unknown condition: {condition}")


def train_one_standard_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    batches: Sequence[F64Batch],
) -> tuple[float, int]:
    """Train sequentially over all batches once (no filtering, no shuffle)."""
    is_binary = bool(getattr(model, "is_binary", False))
    model.train()
    total_loss = 0.0
    total_n = 0
    steps = 0
    for b in batches:
        optimizer.zero_grad()
        logits = model(b.X)
        loss = compute_ce_loss(logits, b.y, is_binary=is_binary, reduction="mean")
        loss.backward()
        optimizer.step()
        bs = len(b.y)
        total_loss += float(loss.item()) * bs
        total_n += bs
        steps += 1
    return (total_loss / total_n if total_n > 0 else float("inf")), steps


def run_alg2_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    batches: Sequence[F64Batch],
    lambda_val: float,
    epoch: int,
    sort_batches: bool = True,
    empty_easy_policy: str = "no_update",
) -> Alg2EpochResult:
    """Execute one deterministic epoch of Algorithm 2 (Dynamic DDCL SPL).

    Parameters
    ----------
    sort_batches : bool
        True for Algorithm 2 (conditions A, A_prime, B, C, D).
        False for no-sort ablations (conditions E1, E2) that preserve input order.
    empty_easy_policy : str
        - ``"no_update"``: train(empty) returns +inf -> 0 updates, H not reintroduced.
        - ``"return_zero"``: train(empty) returns 0.0 -> if 0 < lambda, train on H.
        - ``"min_loss_batch"``: promote lowest-loss batch from H to E.
    """
    if empty_easy_policy not in ("no_update", "return_zero", "min_loss_batch"):
        raise ValueError(f"Unknown empty_easy_policy: {empty_easy_policy}")

    losses = evaluate_batch_losses_f64(model, batches)
    mean_loss_before = float(np.mean(losses)) if losses else float("inf")

    easy_items: list[tuple[int, float, F64Batch]] = []
    hard_items: list[tuple[int, float, F64Batch]] = []
    for pos, (b, lb) in enumerate(zip(batches, losses)):
        if lb < lambda_val:
            easy_items.append((pos, lb, b))
        else:
            hard_items.append((pos, lb, b))

    empty_easy_triggered = len(easy_items) == 0

    if sort_batches:
        # Sort by loss ascending; break exact ties deterministically by batch_id (content identity, not input pos)
        easy_items.sort(key=lambda item: (item[1], item[2].batch_id))
        hard_items.sort(key=lambda item: (item[1], item[2].batch_id))

    if empty_easy_triggered and empty_easy_policy == "min_loss_batch" and hard_items:
        # Pick minimum-loss batch regardless of sort_batches
        min_idx = min(range(len(hard_items)), key=lambda i: (hard_items[i][1], hard_items[i][2].batch_id))
        easy_items.append(hard_items.pop(min_idx))

    easy_batches = [item[2] for item in easy_items]
    hard_batches = [item[2] for item in hard_items]

    # Kendall tau between DDCL rank of easy batches and their actual train order
    ktau: float | None = None
    if len(easy_batches) >= 2:
        ranks = [b.ddcl_rank for b in easy_batches]
        if len(set(ranks)) >= 2:
            val, _ = kendalltau(ranks, list(range(len(ranks))))
            ktau = None if math.isnan(val) else float(val)

    total_steps = 0
    reintroduced_hard = False

    if not easy_batches:
        if empty_easy_policy == "no_update":
            pass1_eval_loss = float("inf")
        elif empty_easy_policy == "return_zero":
            pass1_eval_loss = 0.0
            if pass1_eval_loss < lambda_val and hard_batches:
                _, steps2 = train_one_standard_epoch(model, optimizer, hard_batches)
                total_steps += steps2
                reintroduced_hard = True
        else:
            pass1_eval_loss = float("inf")
    else:
        _, steps1 = train_one_standard_epoch(model, optimizer, easy_batches)
        total_steps += steps1

        # Re-evaluate mean loss on easy batches after Pass 1 (order-invariant definition of L)
        easy_losses_after = evaluate_batch_losses_f64(model, easy_batches)
        pass1_eval_loss = float(np.mean(easy_losses_after))

        if pass1_eval_loss < lambda_val and hard_batches:
            union_batches = easy_batches + hard_batches
            _, steps2 = train_one_standard_epoch(model, optimizer, union_batches)
            total_steps += steps2
            reintroduced_hard = True

    n_batches = len(batches)
    n_easy = 0 if (empty_easy_triggered and empty_easy_policy != "min_loss_batch") else len(easy_batches)
    n_hard = n_batches - n_easy

    return Alg2EpochResult(
        epoch=epoch,
        lambda_val=float(lambda_val),
        n_batches=n_batches,
        n_easy=n_easy,
        n_hard=n_hard,
        accepted_ratio=(n_easy / n_batches) if n_batches > 0 else 0.0,
        reintroduced_hard=reintroduced_hard,
        empty_easy_triggered=empty_easy_triggered,
        optimizer_steps=total_steps,
        mean_loss_before=mean_loss_before,
        pass1_eval_loss=pass1_eval_loss,
        kendall_tau=ktau,
    )


def prepare_real_ddcl_problem(
    dataset_id: str,
    seed: int,
    data_config_path: Path,
    split_cfg: dict[str, Any],
    bins_cfg: dict[str, Any],
    strategy: str,
    batch_size: int,
    splits_dir: Path,
) -> tuple[ProcessedSplit, list[F64Batch], int]:
    """Load real dataset from HF, split 70/20/10, scale train-only, and build DDCL batches."""
    bundle = load_dataset_from_hf(data_config_path, dataset_id)
    split_spec = resolve_split_spec(split_cfg)
    split_bundle = get_or_create_split(bundle, seed, spec=split_spec, splits_dir=splits_dir)
    processed = prepare_processed_split(bundle, split_bundle)

    geom = compute_geometry(processed.X_train_raw, processed.y_train)
    part = partition_by_class(
        geom.normalized_distances,
        processed.y_train,
        n_levels=int(bins_cfg["n_levels"]),
        grid_points=int(bins_cfg["kde_grid_points"]),
    )
    curr = create_curriculum(
        strategy=strategy,
        sample_ids=list(processed.train_ids),
        normalized_distances=geom.normalized_distances,
        bin_assignments=part.bin_assignments,
        seed=seed,
        train_order="default",
    )
    ddcl_batches = make_f64_batches(
        processed.X_train_scaled,
        processed.y_train,
        processed.train_ids,
        curr.ordered_train_ids,
        batch_size=batch_size,
    )
    return processed, ddcl_batches, bundle.n_classes


def bayes_noise_reference(rho: float, lambda_val: float, batch_size: int = 32) -> tuple[float, float]:
    """Return (H(rho), exact Bayes-optimal batch acceptance rate P(L_b < lambda_val))."""
    if rho <= 0.0:
        return 0.0, 1.0 if lambda_val > 0.0 else 0.0
    if rho >= 0.5:
        h = math.log(2.0)
        return h, 1.0 if h < lambda_val else 0.0
    h = -(rho * math.log(rho) + (1.0 - rho) * math.log(1.0 - rho))
    loss_clean = -math.log(1.0 - rho)
    loss_flip = -math.log(rho)
    # Batch loss with k flipped labels out of batch_size: ((B - k)*loss_clean + k*loss_flip) / B
    prob = 0.0
    for k in range(batch_size + 1):
        lb = ((batch_size - k) * loss_clean + k * loss_flip) / batch_size
        if lb < lambda_val:
            prob += float(binom.pmf(k, batch_size, rho))
    return float(h), float(prob)


def generate_tn3_dataset(
    rho: float,
    n_train: int = 2000,
    n_eval: int = 10000,
    dim: int = 20,
    data_seed: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate synthetic 20D linear-boundary binary dataset with symmetric label flip rho."""
    rng_x = np.random.RandomState(data_seed)
    X_train = rng_x.normal(0.0, 1.0, size=(n_train, dim)).astype(np.float64)
    X_eval = rng_x.normal(0.0, 1.0, size=(n_eval, dim)).astype(np.float64)

    y_train_clean = (X_train.sum(axis=1) > 0.0).astype(np.int64)
    y_eval_clean = (X_eval.sum(axis=1) > 0.0).astype(np.int64)

    # Independent flip RNG keyed deterministically by (data_seed, rho_milles)
    rho_key = int(round(rho * 10_000))
    rng_flip = np.random.RandomState(data_seed * 100_000 + rho_key + 1)
    flip_train = rng_flip.rand(n_train) < rho
    flip_eval = rng_flip.rand(n_eval) < rho

    y_train = np.where(flip_train, 1 - y_train_clean, y_train_clean).astype(np.int64)
    y_eval = np.where(flip_eval, 1 - y_eval_clean, y_eval_clean).astype(np.int64)

    h = hashlib.sha256()
    for arr in (X_train, y_train, X_eval, y_eval):
        h.update(arr.tobytes())
    return X_train, y_train, X_eval, y_eval, h.hexdigest()


def generate_tn4_dataset(
    k_classes: int,
    n_train: int = 2340,
    n_eval: int = 4680,
    dim: int = 20,
    class_sep: float = 2.2,
    data_seed: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate balanced K-class synthetic dataset in R^dim with fixed total sample size.

    Centers are placed symmetrically on a sphere of radius ``class_sep`` with isotropic
    unit-variance Gaussian clusters, then standardized using train statistics only.
    """
    if n_train % k_classes != 0 or n_eval % k_classes != 0:
        raise ValueError(f"n_train={n_train} and n_eval={n_eval} must be divisible by k_classes={k_classes}")

    rng = np.random.RandomState(data_seed * 1000 + k_classes)
    # Deterministic well-separated class centers on sphere of radius class_sep
    if k_classes <= dim:
        centers = np.zeros((k_classes, dim), dtype=np.float64)
        for c in range(k_classes):
            centers[c, c] = class_sep
    else:
        centers = np.zeros((k_classes, dim), dtype=np.float64)
        for c in range(dim):
            centers[c, c] = class_sep
        for c in range(dim, min(k_classes, 2 * dim)):
            centers[c, c - dim] = -class_sep
        for c in range(2 * dim, k_classes):
            v = rng.normal(0.0, 1.0, size=dim)
            v /= max(float(np.linalg.norm(v)), 1e-12)
            centers[c] = v * class_sep

    per_train = n_train // k_classes
    per_eval = n_eval // k_classes

    X_tr_list, y_tr_list = [], []
    X_ev_list, y_ev_list = [], []
    for c in range(k_classes):
        X_tr_list.append(centers[c] + rng.normal(0.0, 1.0, size=(per_train, dim)))
        y_tr_list.append(np.full(per_train, c, dtype=np.int64))
        X_ev_list.append(centers[c] + rng.normal(0.0, 1.0, size=(per_eval, dim)))
        y_ev_list.append(np.full(per_eval, c, dtype=np.int64))

    X_train = np.vstack(X_tr_list).astype(np.float64)
    y_train = np.concatenate(y_tr_list).astype(np.int64)
    X_eval = np.vstack(X_ev_list).astype(np.float64)
    y_eval = np.concatenate(y_ev_list).astype(np.int64)

    # Permute rows once deterministically so batches are class-balanced (not class-blocked)
    p_tr = rng.permutation(n_train)
    p_ev = rng.permutation(n_eval)
    X_train, y_train = X_train[p_tr], y_train[p_tr]
    X_eval, y_eval = X_eval[p_ev], y_eval[p_ev]

    # Standardize using train stats only
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std < 1e-12] = 1.0
    X_train = (X_train - mean) / std
    X_eval = (X_eval - mean) / std

    h = hashlib.sha256()
    for arr in (X_train, y_train, X_eval, y_eval):
        h.update(arr.tobytes())
    return X_train, y_train, X_eval, y_eval, h.hexdigest()


def paired_ci(diffs: Sequence[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via two-sided Student-t interval on paired differences."""
    from scipy import stats

    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return mean, mean, mean
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean, mean - t_crit * se, mean + t_crit * se
