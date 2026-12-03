"""Validation of the experiment matrix (datasets x strategies x seeds) in an experiment config."""

import json
import warnings

import pytest

from dddcl.runner import ConfigError, validate_matrix_config


@pytest.fixture
def release_dir(tmp_path):
    """A fake local release whose manifest lists three datasets."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "datasets": {"haberman": {}, "banknote": {}, "pima": {}}}),
        encoding="utf-8",
    )
    return tmp_path


def _cfg(**overrides):
    cfg = {
        "datasets": ["haberman", "pima"],
        "strategies": ["no_curriculum", "ddcl_point"],
        "seeds": [0, 1, 2],
    }
    cfg.update(overrides)
    return cfg


def test_valid_config_passes(release_dir):
    validate_matrix_config(_cfg(), release_dir=release_dir)


def test_unknown_strategy_is_reported_with_suggestion(release_dir):
    with pytest.raises(ConfigError, match=r"Unknown strategy 'ddcl_pont'.*Did you mean 'ddcl_point'"):
        validate_matrix_config(_cfg(strategies=["ddcl_pont"]), release_dir=release_dir)


def test_unknown_dataset_is_reported_with_suggestion(release_dir):
    with pytest.raises(ConfigError, match=r"Unknown dataset 'bankknote'.*Did you mean 'banknote'"):
        validate_matrix_config(_cfg(datasets=["bankknote"]), release_dir=release_dir)


def test_all_problems_are_reported_together(release_dir):
    cfg = _cfg(datasets=["nope"], strategies=["bad", "ddcl_point", "ddcl_point"], seeds=[0, "1", -2])
    with pytest.raises(ConfigError) as exc:
        validate_matrix_config(cfg, release_dir=release_dir)
    message = str(exc.value)
    assert "Unknown dataset 'nope'" in message
    assert "Unknown strategy 'bad'" in message
    assert "duplicated" in message and "ddcl_point" in message
    assert "non-negative integers" in message


@pytest.mark.parametrize("key", ["datasets", "strategies", "seeds"])
def test_missing_or_empty_list_is_rejected(release_dir, key):
    for bad in ([], None, "haberman"):
        with pytest.raises(ConfigError, match=f"'{key}' must be a non-empty list"):
            validate_matrix_config(_cfg(**{key: bad}), release_dir=release_dir)


def test_dataset_names_unchecked_without_manifest_only_warns(tmp_path):
    with pytest.warns(UserWarning, match="dataset names not checked"):
        validate_matrix_config(_cfg(datasets=["whatever"]), release_dir=tmp_path / "missing")


def test_strategy_errors_are_still_raised_without_manifest(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ConfigError, match="Unknown strategy"):
            validate_matrix_config(_cfg(strategies=["bad"]), release_dir=tmp_path / "missing")


# ---- optimizer section -------------------------------------------------------------------------------------

from dddcl.runner import build_optimizer, resolve_optimizer_config  # noqa: E402


def test_optimizer_defaults_match_pytorch_adam():
    import torch

    r = resolve_optimizer_config(None)
    assert r == {"name": "adam", "lr": 0.001, "weight_decay": 0.0, "betas": [0.9, 0.999], "eps": 1e-8}
    opt = build_optimizer([torch.nn.Parameter(torch.zeros(1))], {"name": "adam"})
    g = opt.param_groups[0]
    assert (g["lr"], g["weight_decay"], g["betas"], g["eps"]) == (0.001, 0.0, (0.9, 0.999), 1e-8)


def test_optimizer_values_come_from_config():
    import torch

    opt = build_optimizer(
        [torch.nn.Parameter(torch.zeros(1))],
        {"name": "Adam", "lr": 0.01, "weight_decay": 0.1, "betas": [0.8, 0.9], "eps": 1e-6},
    )
    g = opt.param_groups[0]
    assert (g["lr"], g["weight_decay"], g["betas"], g["eps"]) == (0.01, 0.1, (0.8, 0.9), 1e-6)


def test_unknown_optimizer_name_and_keys_are_rejected(release_dir):
    with pytest.raises(ConfigError, match=r"Unknown optimizer 'adamm'.*Did you mean 'adam'"):
        validate_matrix_config(_cfg(optimizer={"name": "adamm"}), release_dir=release_dir)
    with pytest.raises(ConfigError, match="Unknown optimizer"):
        validate_matrix_config(_cfg(optimizer={"name": "adam", "momentum": 0.9}), release_dir=release_dir)


# ---- train_order and conflicts with runs already in runs_dir ------------------------------------------------

def test_train_order_values(release_dir):
    validate_matrix_config(_cfg(train_order="class_blocks"), release_dir=release_dir)
    with pytest.raises(ConfigError, match=r"Unknown train_order 'class_block'.*Did you mean 'class_blocks'"):
        validate_matrix_config(_cfg(train_order="class_block"), release_dir=release_dir)


def _fake_completed_run(runs_dir, run_id, **saved):
    d = runs_dir / run_id
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    base = {
        "epochs": 5, "batch_size": 32, "learning_rate": 0.001, "weight_decay": 0.0,
        "lambda_init": 0.4, "lambda_max": 0.6, "lambda_growth": 1.1,
        "pace_policy": "replay_easy_then_union",
    }
    (d / "resolved_config.json").write_text(json.dumps({**base, **saved}), encoding="utf-8")


def test_changing_train_order_with_the_same_runs_dir_is_rejected(tmp_path, release_dir):
    runs = tmp_path / "runs"
    _fake_completed_run(runs, "haberman_no_curriculum_s0")
    cfg = _cfg(runs_dir=str(runs), datasets=["haberman"], strategies=["no_curriculum"], seeds=[0])
    validate_matrix_config(cfg, release_dir=release_dir)  # same config as the saved run: fine
    with pytest.raises(ConfigError, match=r"(?s)already holds completed runs.*train_order=None.*class_blocks"):
        validate_matrix_config({**cfg, "train_order": "class_blocks"}, release_dir=release_dir)


def test_changing_epochs_with_the_same_runs_dir_is_rejected(tmp_path, release_dir):
    runs = tmp_path / "runs"
    _fake_completed_run(runs, "haberman_no_curriculum_s0")
    cfg = _cfg(runs_dir=str(runs), datasets=["haberman"], strategies=["no_curriculum"], seeds=[0], epochs=200)
    with pytest.raises(ConfigError, match=r"epochs=5, config says 200"):
        validate_matrix_config(cfg, release_dir=release_dir)


def test_non_completed_or_other_runs_never_conflict(tmp_path, release_dir):
    runs = tmp_path / "runs"
    d = runs / "haberman_no_curriculum_s0"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    cfg = _cfg(runs_dir=str(runs), datasets=["haberman"], strategies=["no_curriculum"], seeds=[0], train_order="class_blocks")
    validate_matrix_config(cfg, release_dir=release_dir)


# ---- per-group train_order -----------------------------------------------------------------------------------

from dddcl.runner import STRATEGY_ORDER_GROUP, resolve_run_settings, resolve_train_orders  # noqa: E402


def test_train_order_mapping_defaults_missing_groups_to_default():
    assert resolve_train_orders({"no_curriculum": "author"}) == {
        "no_curriculum": "author", "curriculum_density": "default", "curriculum_point": "default",
    }
    assert resolve_train_orders(None) == {"no_curriculum": "default", "curriculum_density": "default", "curriculum_point": "default"}


@pytest.mark.parametrize("scalar, expected", [("default", "default"), ("author", "author"), ("split", "default"), ("class_blocks", "author")])
def test_scalar_train_order_applies_to_every_group(scalar, expected):
    assert set(resolve_train_orders(scalar).values()) == {expected}


def test_train_order_mapping_errors_have_suggestions(release_dir):
    with pytest.raises(ConfigError, match=r"Unknown train_order key 'curriculum_densty'.*Did you mean 'curriculum_density'"):
        validate_matrix_config(_cfg(train_order={"curriculum_densty": "author"}), release_dir=release_dir)
    with pytest.raises(ConfigError, match=r"Unknown train_order.curriculum_point 'auth'.*Did you mean 'author'"):
        validate_matrix_config(_cfg(train_order={"curriculum_point": "auth"}), release_dir=release_dir)


def test_every_strategy_maps_to_a_group():
    from dddcl.curriculum.scoring import VALID_STRATEGIES

    assert set(STRATEGY_ORDER_GROUP) == set(VALID_STRATEGIES)


def test_run_order_follows_the_strategys_group_and_keeps_legacy_names():
    cfg = {"train_order": {"no_curriculum": "author", "curriculum_density": "default", "curriculum_point": "default"}}
    orders = {s: resolve_run_settings(cfg, "haberman", s)["train_order"] for s in STRATEGY_ORDER_GROUP}
    assert orders == {
        "no_curriculum": "class_blocks", "self_paced": "class_blocks",
        "ddcl_density": "split", "sp_ddcl_density": "split",
        "ddcl_point": "split", "sp_ddcl_point": "split",
    }
    # `train_order` is recorded in resolved_config only for the non-default order (fingerprints of old runs stay)
    assert resolve_run_settings(cfg, "haberman", "no_curriculum")["fields"]["train_order"] == "class_blocks"
    assert "train_order" not in resolve_run_settings(cfg, "haberman", "ddcl_density")["fields"]


def test_shuffle_is_only_a_value_of_the_no_curriculum_group(release_dir):
    validate_matrix_config(_cfg(train_order={"no_curriculum": "shuffle"}), release_dir=release_dir)
    for value in ({"curriculum_density": "shuffle"}, {"curriculum_point": "shuffle"}, "shuffle"):
        with pytest.raises(ConfigError, match="Unknown train_order"):
            validate_matrix_config(_cfg(train_order=value), release_dir=release_dir)


def test_shuffle_applies_to_the_no_curriculum_strategy_only():
    cfg = {"train_order": {"no_curriculum": "shuffle"}}
    settings = {s: resolve_run_settings(cfg, "haberman", s) for s in STRATEGY_ORDER_GROUP}
    assert [s for s, v in settings.items() if v["shuffle_each_epoch"]] == ["no_curriculum"]
    assert {v["order_source"] for v in settings.values()} == {"default"}  # the base order is the default one
    assert settings["no_curriculum"]["fields"]["train_order"] == "shuffle"
    assert settings["no_curriculum"]["tag_info"]["train_order"] == "shuffle"
    # self_paced shares the config key but runs as `default`: same fingerprint fields as without the option
    assert settings["self_paced"]["fields"] == resolve_run_settings({}, "haberman", "self_paced")["fields"]


def test_switching_to_shuffle_with_the_same_runs_dir_is_rejected(tmp_path, release_dir):
    runs = tmp_path / "runs"
    _fake_completed_run(runs, "haberman_no_curriculum_s0")
    cfg = _cfg(runs_dir=str(runs), datasets=["haberman"], strategies=["no_curriculum"], seeds=[0])
    with pytest.raises(ConfigError, match=r"(?s)already holds completed runs.*train_order=None.*shuffle"):
        validate_matrix_config({**cfg, "train_order": {"no_curriculum": "shuffle"}}, release_dir=release_dir)


def test_conflict_check_is_per_strategy(tmp_path, release_dir):
    runs = tmp_path / "runs"
    _fake_completed_run(runs, "haberman_ddcl_density_s0")
    cfg = _cfg(runs_dir=str(runs), datasets=["haberman"], strategies=["ddcl_density"], seeds=[0])
    # only `no_curriculum` is switched to author: the saved density run still matches
    validate_matrix_config({**cfg, "train_order": {"no_curriculum": "author"}}, release_dir=release_dir)
    with pytest.raises(ConfigError, match="already holds completed runs"):
        validate_matrix_config({**cfg, "train_order": {"curriculum_density": "author"}}, release_dir=release_dir)
