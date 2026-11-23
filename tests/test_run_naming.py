"""tracking.auto_tags / tracking.run_name / run_suffix: what a run is called and tagged on W&B."""

import json
import sys
import types
from pathlib import Path

import pytest

import dddcl.runner as R
from dddcl.errors import ConfigError
from dddcl.tracking import (
    ENSEMBLE_RUN_FIELDS,
    SINGLE_RUN_FIELDS,
    build_run_tags,
    format_run_name,
    validate_tracking_config,
)

ROOT = Path(__file__).resolve().parents[1]
INFO = {"architecture": "author", "train_order": "default", "warmup_epochs": 10, "author_dataset": True, "learning_rate": 0.001}


# ---- tags ---------------------------------------------------------------------------------------------------------

def test_default_tags_are_unchanged_when_auto_tags_is_absent():
    assert build_run_tags({"tags": ["final"]}, "haberman", "self_paced", INFO) == ["final", "haberman", "self_paced"]


def test_auto_tags_follow_the_listed_order_and_use_field_value_form():
    cfg = {"tags": ["reproduction"], "auto_tags": ["architecture", "dataset", "warmup_epochs", "strategy", "learning_rate"]}
    assert build_run_tags(cfg, "pima", "ddcl_point", INFO) == [
        "reproduction", "architecture:author", "pima", "warmup_epochs:10", "ddcl_point", "learning_rate:0.001",
    ]


def test_booleans_are_lower_case_and_duplicates_are_dropped():
    cfg = {"tags": ["architecture:author"], "auto_tags": ["author_dataset", "architecture"]}
    assert build_run_tags(cfg, "pima", "x", INFO) == ["architecture:author", "author_dataset:true"]


def test_an_empty_auto_tags_list_means_no_automatic_tags():
    assert build_run_tags({"tags": ["a"], "auto_tags": []}, "pima", "x", INFO) == ["a"]


# ---- run name -----------------------------------------------------------------------------------------------------

def test_run_name_fills_placeholders_and_appends_the_suffix_automatically():
    fields = {"dataset": "banknote", "strategy": "ddcl_point", "seed": 3, "suffix": "x", "architecture": "author"}
    assert format_run_name("{dataset}_{strategy}_s{seed}", fields) == "banknote_ddcl_point_s3_x"
    assert format_run_name("{architecture}-{dataset}", fields) == "author-banknote_x"
    assert format_run_name(None, fields) is None and format_run_name("", fields) is None


def test_an_empty_suffix_adds_nothing():
    fields = {"dataset": "banknote", "strategy": "ddcl_point", "seed": 3, "suffix": ""}
    assert format_run_name("{dataset}_{strategy}_s{seed}", fields) == "banknote_ddcl_point_s3"
    assert format_run_name("{dataset}_{strategy}_s{seed}", {k: v for k, v in fields.items() if k != "suffix"}) == "banknote_ddcl_point_s3"


# ---- validation ---------------------------------------------------------------------------------------------------

def test_valid_tracking_section_passes():
    validate_tracking_config({
        "mode": "offline", "project": "p", "tags": ["a"], "auto_tags": ["dataset", "warmup_epochs"],
        "run_name": "{dataset}_s{seed}_{architecture}",
    })
    validate_tracking_config(None)
    validate_tracking_config({"auto_tags": ["author_dataset"]}, ENSEMBLE_RUN_FIELDS)


def test_all_problems_in_the_tracking_section_are_reported_together():
    bad = {"mode": "ofline", "taggs": [], "auto_tags": ["datset", "strategy", "strategy"], "run_name": "{data}_{seed}",
           "tags": "x"}
    with pytest.raises(ConfigError) as exc:
        validate_tracking_config(bad)
    message = str(exc.value)
    for placeholder in ("{suffix}", "{run_id}"):
        with pytest.raises(ConfigError, match="appended automatically"):
            validate_tracking_config({"run_name": f"{{dataset}}{placeholder}"})
    assert "Unknown tracking key 'taggs'" in message and "Did you mean 'tags'" in message
    assert "Unknown tracking.mode 'ofline'" in message and "Did you mean 'offline'" in message
    assert "Unknown tracking.auto_tags field 'datset'" in message and "Did you mean 'dataset'" in message
    assert "duplicated entries" in message
    assert "Unknown placeholder '{data}'" in message and "Did you mean 'dataset'" in message
    assert "tracking.tags must be a list of strings" in message


def test_fields_differ_between_single_runs_and_ensembles():
    with pytest.raises(ConfigError, match="Unknown tracking.auto_tags field 'spl_algorithm'"):
        validate_tracking_config({"auto_tags": ["spl_algorithm"]}, ENSEMBLE_RUN_FIELDS)
    with pytest.raises(ConfigError, match="Unknown tracking.auto_tags field 'independent_init'"):
        validate_tracking_config({"auto_tags": ["independent_init"]}, SINGLE_RUN_FIELDS)


def test_validate_matrix_config_checks_tracking_and_suffix(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"datasets": {"haberman": {}}}), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "strategies": ["self_paced"], "seeds": [0],
           "tracking": {"auto_tags": ["architecture"], "run_name": "{dataset}", "run_suffix": "ok-1.2"}}
    R.validate_matrix_config(cfg, release_dir=tmp_path)
    with pytest.raises(ConfigError, match="Unknown tracking.auto_tags field 'architectur'"):
        R.validate_matrix_config({**cfg, "tracking": {"auto_tags": ["architectur"]}}, release_dir=tmp_path)
    for bad in ("a b", "a/b", "x" * 61, 3, "_author"):
        with pytest.raises(ConfigError, match="run_suffix"):
            R.validate_matrix_config({**cfg, "tracking": {"run_suffix": bad}}, release_dir=tmp_path)
    with pytest.raises(ConfigError, match="moved|now lives in the `tracking` section"):
        R.validate_matrix_config({**cfg, "run_suffix": "old_place"}, release_dir=tmp_path)


# ---- run suffix ---------------------------------------------------------------------------------------------------

def test_suffix_is_appended_to_the_run_id_only_when_set():
    assert R.full_run_id({}, "haberman", "self_paced", 3) == "haberman_self_paced_s3"
    assert R.full_run_id({"tracking": {"run_suffix": ""}}, "haberman", "self_paced", 3) == "haberman_self_paced_s3"
    assert R.full_run_id({"tracking": {"run_suffix": "author_arch"}}, "haberman", "self_paced", 3) == "haberman_self_paced_s3_author_arch"
    assert R.run_id_tail({}) == "" and R.run_id_tail({"tracking": {"run_suffix": "v2"}}) == "_v2"


def test_dry_run_lists_suffixed_run_ids(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "datasets: [haberman]\nstrategies: [no_curriculum]\nseeds: [0, 1]\ntracking: {run_suffix: v2}\n"
        f"runs_dir: {(tmp_path / 'runs').as_posix()}\n", encoding="utf-8")
    plan = R.dry_run_matrix(cfg)
    assert [r["run_id"] for r in plan["runs"]] == ["haberman_no_curriculum_s0_v2", "haberman_no_curriculum_s1_v2"]


def test_a_run_with_another_suffix_is_not_a_conflict(tmp_path):
    runs = tmp_path / "runs"
    d = runs / "haberman_self_paced_s0"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "resolved_config.json").write_text(json.dumps(R.resolve_run_settings({}, "haberman", "self_paced")["fields"]), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "strategies": ["self_paced"], "seeds": [0], "runs_dir": str(runs)}
    changed = {**cfg, "spl": {"algorithm": "author"}}
    assert R.find_run_conflicts(changed)                                     # same ids, other config: conflict
    assert R.find_run_conflicts({**changed, "tracking": {"run_suffix": "author"}}) == []  # other ids: nothing to clash with


# ---- end to end: what W&B really receives -------------------------------------------------------------------------

@pytest.mark.skipif(
    not (ROOT / "hf_release" / "manifest.json").is_file() or not (ROOT / "outputs" / "splits").is_dir(),
    reason="needs the local dataset release and generated splits",
)
def test_a_real_run_sends_tags_name_and_suffixed_id_to_wandb(tmp_path, monkeypatch):
    captured = {}

    class _Run:
        url = None
        summary = types.SimpleNamespace(update=lambda *_: None)

        def log(self, *a, **k): pass
        def finish(self): pass

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda **kw: captured.update(kw) or _Run()))
    cfg = R.load_yaml_or_json_config(ROOT / "configs" / "single_model.yaml")
    cfg.update(epochs=1, spl={**cfg["spl"], "algorithm": "author", "warmup_epochs": 0},
               train_order={"no_curriculum": "author", "curriculum_density": "default", "curriculum_point": "default"})
    cfg["architecture"] = str(ROOT / "configs" / "architecture" / "author.yaml")
    cfg["tracking"] = {  # explicit, so the test does not depend on what configs/single_model.yaml lists
        "mode": "offline", "tags": ["reproduction", "final", "headline"], "run_name": "{dataset}_{strategy}_s{seed}",
        "run_suffix": "t1",
        "auto_tags": ["dataset", "strategy", "architecture", "train_order", "spl_algorithm", "warmup_epochs", "optimizer", "epochs"],
    }
    res = R.execute_single_run(cfg, "haberman", "self_paced", 0, runs_dir=tmp_path,
                               splits_dir=ROOT / "outputs" / "splits", release_dir=ROOT / "hf_release")
    assert res["run_id"] == "haberman_self_paced_s0_t1"
    assert captured["id"] == "haberman_self_paced_s0_t1" and captured["name"] == "haberman_self_paced_s0_t1"
    assert captured["tags"] == [
        "reproduction", "final", "headline", "haberman", "self_paced", "architecture:author", "train_order:author",
        "spl_algorithm:author", "warmup_epochs:0", "optimizer:adam", "epochs:1",
    ]
    assert (tmp_path / "haberman_self_paced_s0_t1" / "status.json").is_file()
