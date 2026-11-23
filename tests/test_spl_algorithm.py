"""spl.algorithm / spl.warmup_epochs: config handling and the authors' SPL epoch."""

import json

import pytest
import torch

import dddcl.runner as R
from dddcl.errors import ConfigError
from dddcl.models.mlp import create_mlp_model
from dddcl.training.loop import BatchData, train_dddcl_model, train_single_epoch_author_spl


# ---- config ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spl, expected",
    [
        (None, ("default", 0)),
        ({}, ("default", 0)),
        ({"algorithm": "default"}, ("default", 0)),
        ({"algorithm": "author"}, ("author", 0)),             # the algorithm does not include a warm-up
        ({"algorithm": "author", "warmup_epochs": 10}, ("author", 10)),
        ({"algorithm": "author", "warmup_epochs": 0}, ("author", 0)),
        ({"algorithm": "default", "warmup_epochs": 10}, ("default", 10)),
    ],
)
def test_spl_settings_and_defaults(spl, expected):
    assert R.resolve_spl_settings(spl) == expected


def test_invalid_spl_values_are_reported_with_suggestions():
    with pytest.raises(ConfigError, match=r"Unknown spl.algorithm 'auther'.*Did you mean 'author'"):
        R.resolve_spl_settings({"algorithm": "auther"})
    for bad in (-1, 2.5, "10", True):
        with pytest.raises(ConfigError, match="warmup_epochs must be a non-negative integer"):
            R.resolve_spl_settings({"warmup_epochs": bad})


def test_validate_matrix_config_checks_spl(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"datasets": {"haberman": {}}}), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "strategies": ["self_paced"], "seeds": [0], "spl": {"algorithm": "author"}}
    R.validate_matrix_config(cfg, release_dir=tmp_path)
    with pytest.raises(ConfigError, match="Unknown spl.algorithm"):
        R.validate_matrix_config({**cfg, "spl": {"algorithm": "x"}}, release_dir=tmp_path)


def test_spl_options_only_change_spl_strategies():
    cfg = {"spl": {"algorithm": "author"}}
    for strategy in ("no_curriculum", "ddcl_density", "ddcl_point"):
        assert R.resolve_run_settings(cfg, "haberman", strategy)["fields"] == R.resolve_run_settings({}, "haberman", strategy)["fields"]
    for strategy in ("self_paced", "sp_ddcl_density", "sp_ddcl_point"):
        assert R.resolve_run_settings(cfg, "haberman", strategy)["fields"]["pace_policy"] == "author_nowarmup_v1"
        assert R.resolve_run_settings({}, "haberman", strategy)["fields"]["pace_policy"] == "replay_easy_then_union"


def test_variant_tags_match_the_gap_analysis_scripts():
    def tag(algorithm, warmup):
        cfg = {"spl": {"algorithm": algorithm, "warmup_epochs": warmup}}
        return R.resolve_run_settings(cfg, "haberman", "self_paced")["fields"]["pace_policy"]

    assert tag("default", 10) == "warmup_then_group_v1"
    assert tag("author", 0) == "author_nowarmup_v1"
    assert tag("author", 10) == "author_intended_v1"
    assert tag("default", 0) == "replay_easy_then_union"


def test_changing_spl_with_the_same_runs_dir_is_rejected(tmp_path):
    runs = tmp_path / "runs"
    d = runs / "haberman_self_paced_s0"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "resolved_config.json").write_text(
        json.dumps(R.resolve_run_settings({}, "haberman", "self_paced")["fields"]), encoding="utf-8"
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"datasets": {"haberman": {}}}), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "strategies": ["self_paced"], "seeds": [0], "runs_dir": str(runs)}
    R.validate_matrix_config(cfg, release_dir=tmp_path)
    with pytest.raises(ConfigError, match=r"(?s)already holds completed runs.*pace_policy"):
        R.validate_matrix_config({**cfg, "spl": {"algorithm": "author"}}, release_dir=tmp_path)


def test_old_name_replay_easy_then_union_v1_is_still_understood(tmp_path):
    # a config written with the old name resolves to the new one ...
    old_cfg = {"pace_policy": "replay_easy_then_union_v1"}
    assert R.resolve_run_settings(old_cfg, "haberman", "self_paced")["fields"]["pace_policy"] == "replay_easy_then_union"
    assert R.resolve_run_settings(old_cfg, "haberman", "self_paced")["pace_policy"] == "replay_easy_then_union"

    # ... and a run saved with the old name is not reported as made with another config
    runs = tmp_path / "runs"
    d = runs / "haberman_self_paced_s0"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    saved = {**R.resolve_run_settings({}, "haberman", "self_paced")["fields"], "pace_policy": "replay_easy_then_union_v1"}
    (d / "resolved_config.json").write_text(json.dumps(saved), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "strategies": ["self_paced"], "seeds": [0], "runs_dir": str(runs)}
    assert R.find_run_conflicts(cfg) == []


# ---- the authors' SPL epoch ------------------------------------------------------------------------------------

def _batches(n_batches=6, size=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n_batches):
        X = torch.randn(size, 3, generator=g)
        y = (X[:, 0] + 0.5 * i * torch.randn(size, generator=g) > 0).long()  # later batches are noisier = harder
        out.append(BatchData(batch_id=i, sample_ids=[f"{i}_{j}" for j in range(size)], X=X, y=y))
    return out


def _model_opt(seed=1):
    model = create_mlp_model(input_dim=3, num_classes=2, hidden_dims=(8,), seed=seed)
    return model, torch.optim.Adam(model.parameters(), lr=0.01)


def test_full_epoch_trains_every_batch_once_then_keeps_only_easy_ones():
    batches = _batches()
    model, opt = _model_opt()
    acct, subset, lam = train_single_epoch_author_spl(model, opt, batches, None, 10.0, 20.0, 1.1)  # lambda huge: all easy
    assert acct.optimizer_steps == len(batches)
    assert sorted(subset) == [b.batch_id for b in batches] and acct.next_subset_size == len(batches)
    assert lam == pytest.approx(11.0)

    model, opt = _model_opt()
    acct, subset, lam = train_single_epoch_author_spl(model, opt, batches, None, -1.0, 0.6, 1.1)  # lambda tiny: none easy
    assert subset is None and lam == -1.0 and acct.easy_batch_ids == []


def test_lambda_growth_is_capped_at_lambda_max():
    model, opt = _model_opt()
    _, _, lam = train_single_epoch_author_spl(model, opt, _batches(), None, 10.0, 10.5, 1.1)
    assert lam == pytest.approx(10.5)


def test_subset_epoch_trains_only_the_subset_and_returns_to_full_data_when_loss_is_below_lambda():
    batches = _batches()
    model, opt = _model_opt()
    acct, subset, lam = train_single_epoch_author_spl(model, opt, batches, [4, 1], 10.0, 20.0, 1.1)
    assert acct.optimizer_steps == 2 and acct.hard_batch_ids == []
    assert subset is None and lam == 10.0   # loss < 10 -> full data again, lambda untouched

    model, opt = _model_opt()
    _, subset, _ = train_single_epoch_author_spl(model, opt, batches, [4, 1], 1e-9, 0.6, 1.1)
    assert subset == [4, 1]                  # loss not below lambda -> stay on the subset


def _train(algorithm, warmup, epochs=14):
    model, opt = _model_opt()
    return train_dddcl_model(
        model, opt, _batches(), "self_paced", epochs, lambda_init=0.9, lambda_max=1.5, lambda_growth=1.1,
        spl_algorithm=algorithm, warmup_epochs=warmup,
    )[1]


def test_warmup_epochs_are_plain_and_leave_lambda_untouched():
    for algorithm in ("default", "author"):
        history = _train(algorithm, 4)
        assert all("next_subset_size" not in h for h in history[:4])
        assert all(h["optimizer_steps"] == 6 and h["lambda"] == 0.9 for h in history[:4])


def test_author_algorithm_never_takes_more_than_one_step_per_batch_per_epoch():
    history = _train("author", 2, epochs=30)
    assert all(h["optimizer_steps"] <= 6 for h in history)
    after_warmup = history[2:]
    assert all("next_subset_size" in h for h in after_warmup)
    assert any(h["next_subset_size"] is not None for h in after_warmup)  # some epoch leads to a subset epoch


def test_default_algorithm_without_warmup_keeps_the_original_record_format():
    history = _train("default", 0, epochs=3)
    assert all("mode" not in h and "next_subset_size" not in h for h in history)  # no `mode` key is recorded any more


def test_author_subset_survives_checkpoint_resume(tmp_path):
    def train(epochs, resume):
        model, opt = _model_opt()
        return train_dddcl_model(
            model, opt, _batches(), "self_paced", epochs, lambda_init=0.9, lambda_max=1.5, lambda_growth=1.1,
            spl_algorithm="author", warmup_epochs=2, checkpoint_dir=tmp_path, resume=resume, run_fingerprint="fp",
        )

    full = train(14, resume=False)[1]
    (tmp_path / "checkpoint.pt").unlink()
    train(7, resume=False)
    resumed = train(14, resume=True)[1]
    assert [h.get("next_subset_size") for h in resumed] == [h.get("next_subset_size") for h in full]
    assert [h["optimizer_steps"] for h in resumed] == [h["optimizer_steps"] for h in full]
