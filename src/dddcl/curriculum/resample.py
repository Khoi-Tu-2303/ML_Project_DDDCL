"""
Train-only SMOTE oversampling within pooled curriculum bins.

The behaviour is set by `SmoteSettings` (config section `smote`). The defaults are the group's own oversampling;
the authors' setting differs only in `bins_ratio` and `classes`:

                      group (default)      authors
  bins_ratio          1.0                  0.5
  classes             all_minority         lowest
  target              majority             majority
  k_neighbors         3                    3
  method              smote                smote
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from imblearn.over_sampling import SMOTE

SMOTE_METHODS = ("smote",)
SMOTE_CLASSES = ("lowest", "all_minority")


@dataclass(frozen=True)
class SmoteSettings:
    """
    method        smote (the only supported oversampler).
    k_neighbors   neighbours used by SMOTE; a class needs more than k samples in a bin to be oversampled.
    bins_ratio    in (0, 1]: share of the candidate bins (bins in which some class has more than k samples) that is
                  oversampled, fewest samples first. 1.0 = every bin that qualifies.
    classes       lowest = only the class with the fewest samples of the bin;
                  all_minority = every class that has fewer samples than the class with the most.
    target        majority = raise the chosen classes to the size of the largest class of the bin;
                  a number in (0, 1] = raise them to that share of it (classes already above it are left alone).
    """

    method: str = "smote"
    k_neighbors: int = 3
    bins_ratio: float = 1.0
    classes: str = "all_minority"
    target: Any = "majority"

    def as_record(self) -> Dict[str, Any]:
        return asdict(self)

    def target_count(self, largest: int) -> int:
        if self.target == "majority":
            return int(largest)
        return int(math.ceil(float(self.target) * largest))


@dataclass(frozen=True)
class ResampleResult:
    """
    Immutable container for resampled features, labels, IDs, bins, and normalized distances.
    """
    X: np.ndarray
    y: np.ndarray
    sample_ids: List[str]
    bin_assignments: np.ndarray
    normalized_distances: np.ndarray
    n_synthetic: int
    resampling_report: Dict[str, Any]


def _oversample(
    X_b: np.ndarray, y_b: np.ndarray, strategy: Dict[int, int], k: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run SMOTE on the samples of one bin and return only the synthetic samples it creates.

    Args:
        X_b: features of the samples in the bin, shape (n_bin, n_features).
        y_b: class labels of those samples, shape (n_bin,).
        strategy: maps each class to grow -> its FINAL number of samples in this bin (not the number to add).
            Passed to imblearn as `sampling_strategy`. Every value must be >= the class's current count, and
            classes not listed are left unchanged. Example: counts {0: 20, 1: 10, 2: 5} with
            strategy {1: 20, 2: 20} adds 10 samples of class 1 and 15 of class 2.
        k: number of nearest neighbours SMOTE interpolates between. Each class in `strategy` needs more than
            k real samples in the bin.
        seed: random_state of SMOTE, so the same input gives the same synthetic samples.

    Returns:
        (X_new, y_new): features, shape (n_added, n_features), and labels, shape (n_added,), of the new samples only.
    """
    sampler = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed)
    X_res, y_res = sampler.fit_resample(X_b, y_b)
    return X_res[len(y_b):], y_res[len(y_b):]  # imblearn appends the new samples after the originals


def resample_curriculum_bins(
    X_raw: np.ndarray,
    y: np.ndarray,
    sample_ids: List[str],
    bin_assignments: np.ndarray,
    normalized_distances: np.ndarray,
    centroids: Dict[int, np.ndarray],
    class_norms: Dict[int, float],
    dataset_id: str,
    seed: int = 42,
    settings: Optional[SmoteSettings] = None,
) -> ResampleResult:
    """
    Apply train-only SMOTE oversampling within pooled curriculum bins.

    `settings` comes from the config section `smote` (see `runner.resolve_smote_settings`): None means SMOTE is
    off and the data is returned unchanged; otherwise it holds every oversampling parameter.

    `X_raw` holds the raw (unscaled) features, the space the centroids live in. SMOTE runs on them directly, so the
    normalised distance of a new sample is measured in the same space as the real samples'. The returned `X` is
    raw too (real rows first, then the new ones); scaling it for training is the caller's job.
    """
    if settings is None:
        return ResampleResult(
            X=X_raw.copy(),
            y=y.copy(),
            sample_ids=list(sample_ids),
            bin_assignments=bin_assignments.copy(),
            normalized_distances=normalized_distances.copy(),
            n_synthetic=0,
            resampling_report={"policy": "none", "synthetic_generated": 0},
        )
    k = settings.k_neighbors

    all_X = [X_raw]
    all_y = [y]
    all_ids = list(sample_ids)
    all_bins = [bin_assignments]
    all_dists = [normalized_distances]

    unique_bins = np.unique(bin_assignments)
    bin_reports: List[Dict[str, Any]] = []
    total_synthetic = 0

    # bins_ratio < 1: only the share of the candidate bins with the fewest samples is considered at all
    selected: Optional[set] = None
    if settings.bins_ratio < 1.0:
        totals: Dict[int, int] = {}
        candidates: List[int] = []
        for b in unique_bins:
            counts = np.unique(y[bin_assignments == b], return_counts=True)[1]
            totals[int(b)] = int(counts.sum())
            if int(counts.max()) > k:
                candidates.append(int(b))
        n_selected = int(len(candidates) * settings.bins_ratio)
        selected = set(sorted(candidates, key=lambda b: (totals[b], b))[:n_selected])

    for b in unique_bins:
        if selected is not None and int(b) not in selected:
            bin_reports.append({"bin": int(b), "status": "not_selected_by_bins_ratio"})
            continue
        mask = (bin_assignments == b)
        X_b = X_raw[mask]
        y_b = y[mask]
        classes_in_bin, counts_in_bin = np.unique(y_b, return_counts=True)

        # Check eligibility: >= 2 classes
        if len(classes_in_bin) < 2:
            bin_reports.append({"bin": int(b), "status": "single_class_skipped", "n_samples": len(y_b)})
            continue

        min_count = int(np.min(counts_in_bin))
        max_count = int(np.max(counts_in_bin))

        if min_count == max_count:
            bin_reports.append({"bin": int(b), "status": "already_balanced", "n_samples": len(y_b)})
            continue

        # Which classes grow, and to what size
        target_n = settings.target_count(max_count)
        by_count = dict(zip((int(c) for c in classes_in_bin), (int(n) for n in counts_in_bin)))
        if settings.classes == "lowest":
            chosen = [min(by_count, key=lambda c: (by_count[c], c))]
        else:
            chosen = [c for c in sorted(by_count) if by_count[c] < max_count]
        strategy = {c: target_n for c in chosen if by_count[c] < target_n}
        if not strategy:
            bin_reports.append({"bin": int(b), "status": "already_at_target", "n_samples": len(y_b)})
            continue

        # SMOTE needs more than k samples in every class it grows
        smallest_chosen = min(by_count[c] for c in strategy)
        if smallest_chosen < k + 1:
            bin_reports.append({
                "bin": int(b),
                "status": f"insufficient_samples_for_k{k}",
                "min_count": smallest_chosen,
                "n_samples": len(y_b)
            })
            continue

        # Oversample this bin
        try:
            X_synth, y_synth = _oversample(X_b, y_b, strategy, k, seed)
            n_new = len(y_synth)

            if n_new > 0:
                # Normalised distance of the new samples to their class centroid
                synth_norm_dists = np.zeros(n_new, dtype=np.float64)
                synth_ids: List[str] = []

                for idx, (x_s, y_s) in enumerate(zip(X_synth, y_synth)):
                    c = int(y_s)
                    mu_c = centroids[c]
                    raw_d = float(np.sqrt(np.sum((x_s - mu_c) ** 2)))
                    norm_scale = class_norms.get(c, 1.0)
                    synth_norm_dists[idx] = raw_d / norm_scale if norm_scale > 1e-12 else 0.0
                    synth_ids.append(f"synth_{dataset_id}_bin{b}_c{c}_{total_synthetic + idx}")

                all_X.append(X_synth)
                all_y.append(y_synth)
                all_ids.extend(synth_ids)
                all_bins.append(np.full(n_new, b, dtype=int))
                all_dists.append(synth_norm_dists)
                total_synthetic += n_new

                bin_reports.append({
                    "bin": int(b),
                    "status": "smote_applied",
                    "synthetic_generated": n_new,
                    "before": dict(by_count),
                    "after": {c: by_count[c] + int(np.sum(y_synth == c)) for c in by_count},
                })
        except Exception as e:
            warnings.warn(f"smote failed in bin {int(b)}: {e}")
            bin_reports.append({"bin": int(b), "status": "smote_failed", "error": str(e)})

    return ResampleResult(
        X=np.concatenate(all_X, axis=0),
        y=np.concatenate(all_y, axis=0),
        sample_ids=all_ids,
        bin_assignments=np.concatenate(all_bins, axis=0),
        normalized_distances=np.concatenate(all_dists, axis=0),
        n_synthetic=total_synthetic,
        resampling_report={
            "policy": "smote",
            "settings": settings.as_record(),
            "synthetic_generated": total_synthetic,
            "bin_details": bin_reports,
        },
    )
