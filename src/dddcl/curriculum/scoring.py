"""
Curriculum scoring and sample ordering strategies.
Implements DDCL-Density, DDCL-Point, No Curriculum, and Self-Paced baselines.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


VALID_STRATEGIES = frozenset({
    "no_curriculum",
    "ddcl_density",
    "ddcl_point",
    "self_paced",
    "sp_ddcl_density",
    "sp_ddcl_point",
})


@dataclass(frozen=True)
class CurriculumResult:
    """
    Immutable container representing the curriculum order of samples for training.
    Strictly separates IDs, distances, group IDs, and scores.
    """
    strategy: str
    ordered_train_ids: List[str]
    distances: Dict[str, float]
    group_ids: Dict[str, int]
    scores: Dict[str, float]
    resampling_report: Dict[str, Any]


ORDER_SOURCES = ("default", "author")


def _author_sort_key(labels: Optional[np.ndarray], source_positions: Optional[np.ndarray], n: int):
    """Key of the authors' class-grouped order: (class label, position in the source file, input index).

    The authors build their pool with `groupby(class)` (`dataset.py:38`), so the classes come one after the other
    (ascending label) and the rows of a class keep the order of the file.
    """
    if labels is None or source_positions is None or len(labels) != n or len(source_positions) != n:
        raise ValueError("train_order='author' needs `labels` and `source_positions`, one per sample")
    return lambda i: (int(labels[i]), float(source_positions[i]), i)


def _order_no_curriculum(
    sample_ids: List[str],
    seed: int,
    train_order: str,
    labels: Optional[np.ndarray],
    source_positions: Optional[np.ndarray],
) -> Tuple[List[str], Dict[str, float]]:
    """No Curriculum / Self-Paced base order.

    default: a fixed pseudo-random permutation derived from `seed`.
    author:  the authors' pool: classes one after the other (ascending label), rows of a class in file order,
             no shuffling. Computed from `labels` and `source_positions`, not from the order of `sample_ids`.
    """
    if train_order == "author":
        key = _author_sort_key(labels, source_positions, len(sample_ids))
        ordered_ids = [sample_ids[i] for i in sorted(range(len(sample_ids)), key=key)]
    else:
        perm = np.random.RandomState(seed).permutation(len(sample_ids))
        ordered_ids = [sample_ids[i] for i in perm]
    return ordered_ids, {sid: float(rank) for rank, sid in enumerate(ordered_ids)}


def _order_density(
    sample_ids: List[str],
    normalized_distances: np.ndarray,
    bin_assignments: np.ndarray,
    train_order: str,
    labels: Optional[np.ndarray],
    source_positions: Optional[np.ndarray],
    is_synthetic: Optional[np.ndarray],
) -> Tuple[List[str], Dict[str, float]]:
    """Order pooled bins by descending sample count, breaking ties by lower bin index.

    default: the count of a bin is its number of real samples (`is_synthetic` False), so oversampling does not move
             a bin forward. Inside a bin, all samples are ordered by normalized distance ascending (ties: sample ID).
    author:  the count of a bin includes the synthetic samples, as the authors sort their bins after SMOTE.
             Inside a bin, the authors' class-grouped order (see `_author_sort_key`): the classes one after the
             other, rows of a class in file order (the distance plays no part).
    """
    if train_order == "author" or is_synthetic is None:
        counted_bins = bin_assignments
    else:
        counted_bins = bin_assignments[~np.asarray(is_synthetic, dtype=bool)]
    bin_counts = Counter(counted_bins)
    sorted_bins = sorted(set(bin_assignments), key=lambda b: (-bin_counts[b], b))
    author_key = _author_sort_key(labels, source_positions, len(sample_ids)) if train_order == "author" else None

    bin_to_samples: Dict[int, List[Tuple[int, str, float]]] = {b: [] for b in sorted_bins}
    for i, (sid, b, d) in enumerate(zip(sample_ids, bin_assignments, normalized_distances)):
        bin_to_samples[b].append((i, sid, float(d)))

    ordered_ids: List[str] = []
    scores: Dict[str, float] = {}
    for b in sorted_bins:
        samples_in_bin = bin_to_samples[b]
        if author_key is not None:
            samples_in_bin.sort(key=lambda s: author_key(s[0]))
        else:
            samples_in_bin.sort(key=lambda s: (s[2], str(s[1])))
        for _, sid, _ in samples_in_bin:
            ordered_ids.append(sid)
            scores[sid] = float(bin_counts[b])  # higher density = higher score = easier
    return ordered_ids, scores


def _order_point(
    sample_ids: List[str],
    normalized_distances: np.ndarray,
    bin_assignments: np.ndarray,
    train_order: str,
    labels: Optional[np.ndarray],
    source_positions: Optional[np.ndarray],
) -> Tuple[List[str], Dict[str, float]]:
    """Point order.

    default: all samples by normalized distance ascending (shorter = easier), ties: sample id.
    author:  the authors' `divide_by_quantile(point_scoring=True)` (`dataset.py`): every pooled bin is built with
             `pd.concat(..., ignore_index=True)`, so each row carries its index *inside its bin*; then
             `pd.concat(bins).sort_index()` sorts on that local index. The result is a round-robin over the
             bins: the 1st row of every bin (bins in ascending index), then the 2nd row of every bin, and so on.
             Inside a bin the rows are in the authors' class-grouped order (see `_author_sort_key`). The
             distance plays no part. A bin that runs out of rows simply drops out of the later rounds.
             Ties on the local index are broken by bin index; pandas' default `sort_index` (quicksort) does not
             promise that order, so the authors' own order inside a round is not exactly reproducible.
             The score is the local index (the round of the sample).
    """
    if train_order == "author":
        author_key = _author_sort_key(labels, source_positions, len(sample_ids))
        members: Dict[int, List[int]] = {}
        for i, b in enumerate(bin_assignments):
            members.setdefault(int(b), []).append(i)
        keyed: List[Tuple[int, int, int]] = []  # (local index in bin, bin, input index)
        for b in sorted(members):
            for local, i in enumerate(sorted(members[b], key=author_key)):
                keyed.append((local, b, i))
        keyed.sort()
        return [sample_ids[i] for _, _, i in keyed], {sample_ids[i]: float(local) for local, _, i in keyed}
    items = sorted(zip(sample_ids, normalized_distances), key=lambda item: (item[1], str(item[0])))
    return [item[0] for item in items], {sid: float(d) for sid, d in items}


def create_curriculum(
    strategy: str,
    sample_ids: List[str],
    normalized_distances: np.ndarray,
    bin_assignments: np.ndarray,
    seed: int = 42,
    resampling_report: Optional[Dict[str, Any]] = None,
    train_order: str = "default",
    labels: Optional[np.ndarray] = None,
    source_positions: Optional[np.ndarray] = None,
    is_synthetic: Optional[np.ndarray] = None,
) -> CurriculumResult:
    """
    Create ordered train IDs and scores for one of the 6 strategies:
    - no_curriculum
    - ddcl_density
    - ddcl_point
    - self_paced (uses random base order, dynamic pace in training)
    - sp_ddcl_density (uses density base order, dynamic pace in training)
    - sp_ddcl_point (uses point base order, dynamic pace in training)

    `train_order` is the config value `train_order.<group>` of the strategy's group: `default` (the group's own
    order) or `author` (the authors' order). What `author` means depends on the strategy, see `_order_no_curriculum`,
    `_order_density` and `_order_point`. With `author`, `labels` (class of each sample) and `source_positions`
    (position of each sample in the source file) are required, one per sample, for every strategy. The point
    strategies also use `bin_assignments`: the authors' order is a round-robin over the bins.

    `is_synthetic` marks the oversampled rows, one bool per sample (None = every sample is real). Only the density
    strategies with `default` use it: synthetic rows stay in the training order but do not count towards bin density.
    """
    n_samples = len(sample_ids)
    if len(normalized_distances) != n_samples or len(bin_assignments) != n_samples:
        raise ValueError("Length mismatch between sample_ids, distances, and bin_assignments")
    if is_synthetic is not None and np.asarray(is_synthetic, dtype=bool).shape != (n_samples,):
        raise ValueError("Length mismatch between sample_ids and is_synthetic")

    dist_map = {sid: float(d) for sid, d in zip(sample_ids, normalized_distances)}
    bin_map = {sid: int(b) for sid, b in zip(sample_ids, bin_assignments)}
    report = resampling_report or {"policy": "none"}

    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy: '{strategy}'. Supported: {sorted(VALID_STRATEGIES)}")
    if train_order not in ORDER_SOURCES:
        raise ValueError(f"Unknown train_order: '{train_order}'. Supported: {list(ORDER_SOURCES)}")

    if strategy in {"no_curriculum", "self_paced"}:
        ordered_ids, scores = _order_no_curriculum(sample_ids, seed, train_order, labels, source_positions)
    elif strategy in {"ddcl_point", "sp_ddcl_point"}:
        ordered_ids, scores = _order_point(
            sample_ids, normalized_distances, bin_assignments, train_order, labels, source_positions
        )
    else:
        ordered_ids, scores = _order_density(
            sample_ids, normalized_distances, bin_assignments, train_order, labels, source_positions, is_synthetic
        )

    return CurriculumResult(
        strategy=strategy,
        ordered_train_ids=ordered_ids,
        distances=dist_map,
        group_ids=bin_map,
        scores=scores,
        resampling_report=report,
    )

