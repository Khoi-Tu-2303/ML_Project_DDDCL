"""Unit tests for W1 Self-Paced Learning Critique engine (TN1-TN4)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "experiment"))

from w1_spl_core import (  # noqa: E402
    bayes_noise_reference,
    build_condition_batches,
    compute_batch_order_divergence,
    create_f64_mlp,
    evaluate_batch_losses_f64,
    generate_tn3_dataset,
    generate_tn4_dataset,
    make_f64_batches,
    max_weight_diff,
    restore_training_state,
    run_alg2_epoch,
    set_full_determinism,
    snapshot_training_state,
    train_one_standard_epoch,
)


def _synthetic_binary_batches(n: int = 160, d: int = 6, batch_size: int = 32, seed: int = 0):
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float64)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    ids = [f"s_{i}" for i in range(n)]
    batches = make_f64_batches(X, y, ids, ids, batch_size=batch_size)
    return X, y, ids, batches


def test_alg2_is_strictly_invariant_to_batch_order_in_float64():
    X, y, ids, base_batches = _synthetic_binary_batches(seed=42)
    set_full_determinism(0)
    m0 = create_f64_mlp(input_dim=6, num_classes=2, hidden_dims=(16, 8), seed=0)
    opt0 = optim.Adam(m0.parameters(), lr=0.01)
    for _ in range(3):
        train_one_standard_epoch(m0, opt0, base_batches)
    snap = snapshot_training_state(m0, opt0)

    states = {}
    for cond in ("A", "A_prime", "B", "C", "D", "E1", "E2"):
        cb = build_condition_batches(base_batches, X, y, ids, cond, batch_size=32, seed=0)
        set_full_determinism(0)
        m = create_f64_mlp(input_dim=6, num_classes=2, hidden_dims=(16, 8), seed=0)
        opt = optim.Adam(m.parameters(), lr=0.01)
        restore_training_state(m, opt, snap)
        for ep in range(5):
            run_alg2_epoch(
                m, opt, cb, lambda_val=0.6, epoch=ep,
                sort_batches=(cond not in ("E1", "E2")),
                empty_easy_policy="no_update",
            )
        states[cond] = {k: v.detach().clone() for k, v in m.state_dict().items()}

    assert max_weight_diff(states["A_prime"], states["A"]) == 0.0
    assert max_weight_diff(states["B"], states["A"]) == 0.0
    assert max_weight_diff(states["C"], states["A"]) == 0.0
    assert max_weight_diff(states["D"], states["A"]) > 1e-6
    assert max_weight_diff(states["E2"], states["E1"]) > 1e-6


def test_cold_start_empty_easy_policies():
    X, y, _, _, _ = generate_tn4_dataset(k_classes=26, n_train=260, n_eval=260, dim=10, data_seed=7)
    ids = [f"r_{i}" for i in range(len(y))]
    batches = make_f64_batches(X, y, ids, ids, batch_size=32)

    # Policy 1: no_update -> 0 optimizer steps, weights unchanged
    set_full_determinism(0)
    m1 = create_f64_mlp(input_dim=10, num_classes=26, hidden_dims=(32,), seed=0, force_multiclass_head=True)
    opt1 = optim.Adam(m1.parameters(), lr=0.001)
    init_state = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    res1 = run_alg2_epoch(m1, opt1, batches, lambda_val=0.4, epoch=0, empty_easy_policy="no_update")
    assert res1.empty_easy_triggered is True
    assert res1.n_easy == 0
    assert res1.optimizer_steps == 0
    assert res1.mean_loss_before > math.log(10)  # near ln(26) ~ 3.26
    assert max_weight_diff(m1.state_dict(), init_state) == 0.0

    # Policy 2: return_zero -> trains on all hard batches immediately
    set_full_determinism(0)
    m2 = create_f64_mlp(input_dim=10, num_classes=26, hidden_dims=(32,), seed=0, force_multiclass_head=True)
    opt2 = optim.Adam(m2.parameters(), lr=0.001)
    res2 = run_alg2_epoch(m2, opt2, batches, lambda_val=0.4, epoch=0, empty_easy_policy="return_zero")
    assert res2.empty_easy_triggered is True
    assert res2.reintroduced_hard is True
    assert res2.optimizer_steps == len(batches)
    assert max_weight_diff(m2.state_dict(), init_state) > 1e-4


def test_bayes_noise_reference_matches_w1_spec_table():
    # Exact values from W1 spec section 6.4 (batch size 32)
    h20, p20_04 = bayes_noise_reference(0.20, 0.4, batch_size=32)
    _, p20_06 = bayes_noise_reference(0.20, 0.6, batch_size=32)
    h30, p30_06 = bayes_noise_reference(0.30, 0.6, batch_size=32)
    _, p40_06 = bayes_noise_reference(0.40, 0.6, batch_size=32)

    assert h20 == pytest.approx(0.5004, abs=1e-3)
    assert p20_04 == pytest.approx(0.204, abs=2e-3)
    assert p20_06 == pytest.approx(0.825, abs=2e-3)
    assert h30 == pytest.approx(0.6109, abs=1e-3)
    assert p30_06 == pytest.approx(0.495, abs=2e-3)
    assert p40_06 == pytest.approx(0.025, abs=2e-3)


def test_synthetic_generators_are_deterministic_and_balanced():
    a = generate_tn3_dataset(rho=0.2, n_train=200, n_eval=500, dim=20, data_seed=100)
    b = generate_tn3_dataset(rho=0.2, n_train=200, n_eval=500, dim=20, data_seed=100)
    assert a[4] == b[4]
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])

    for k in (2, 3, 10, 26):
        X_tr, y_tr, X_ev, y_ev, sha1 = generate_tn4_dataset(k_classes=k, n_train=2340, n_eval=4680, dim=20)
        _, _, _, _, sha2 = generate_tn4_dataset(k_classes=k, n_train=2340, n_eval=4680, dim=20)
        assert sha1 == sha2
        assert X_tr.shape == (2340, 20)
        assert X_ev.shape == (4680, 20)
        counts = np.bincount(y_tr, minlength=k)
        assert np.all(counts == 2340 // k)


def test_batch_order_divergence_metrics():
    same = compute_batch_order_divergence([0, 2, 5, 9])
    assert same["spearman_rho"] == pytest.approx(1.0)
    assert same["kendall_tau"] == pytest.approx(1.0)
    assert same["inversion_rate"] == pytest.approx(0.0)
    assert same["mean_abs_rank_shift"] == pytest.approx(0.0)

    rev = compute_batch_order_divergence([9, 5, 2, 0])
    assert rev["spearman_rho"] == pytest.approx(-1.0)
    assert rev["kendall_tau"] == pytest.approx(-1.0)
    assert rev["inversion_rate"] == pytest.approx(1.0)

    one_swap = compute_batch_order_divergence([0, 2, 1, 3])
    assert one_swap["inversion_rate"] == pytest.approx(1.0 / 6.0)

    tiny = compute_batch_order_divergence([3])
    assert math.isnan(tiny["spearman_rho"])
    assert math.isnan(tiny["inversion_rate"])


def test_uniform_head_mlp_initial_loss_scales_with_ln_k():
    # Near-zero weights give exact ln(K); random Xavier init stays close to ln(K)
    for k in (2, 10, 26):
        X_tr, y_tr, _, _, _ = generate_tn4_dataset(k_classes=k, n_train=260, n_eval=260, dim=20)
        ids = [f"r_{i}" for i in range(len(y_tr))]
        batches = make_f64_batches(X_tr, y_tr, ids, ids, batch_size=32)
        m = create_f64_mlp(input_dim=20, num_classes=k, hidden_dims=(64,), seed=0, force_multiclass_head=True)
        mean_l = float(np.mean(evaluate_batch_losses_f64(m, batches)))
        assert abs(mean_l - math.log(k)) < 0.8
