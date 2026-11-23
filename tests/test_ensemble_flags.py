"""author_dataset / independent_init / independent_split flags of the ensemble config."""

import json

import numpy as np
import pandas as pd
import pytest

from dddcl.data.author_files import load_author_bundle, make_author_split, n_train_file_rows
from dddcl.data.hf import DatasetBundle
from dddcl.data.splits import create_split, load_split, redraw_stratified_validation, save_split
from dddcl.ensemble import (
    ENSEMBLE_MEMBERS,
    MEMBER_ORDER,
    find_ensemble_conflicts,
    member_init_seed,
    member_split_seed,
    plan_ensemble_members,
    resolve_ensemble_flags,
    validate_ensemble_config,
)
from dddcl.errors import ConfigError



def _group_bundle(n=80, seed=0):
    rng = np.random.RandomState(seed)
    frame = pd.DataFrame({"row_id": [f"r{i:03d}" for i in range(n)], "f1": rng.randn(n), "f2": rng.randn(n),
                          "label": (np.arange(n) % 2)})
    return DatasetBundle(dataset_id="toy", frame=frame, feature_columns=["f1", "f2"], label_column="label",
                         row_id_column="row_id", label_meanings={},
                         data_revision="t", manifest_hash="t", n_classes=2)


@pytest.fixture
def author_dir(tmp_path):
    """A fake authors' RealData folder with a Haberman train file (50 rows) and test file (10 rows)."""
    rng = np.random.RandomState(1)
    d = tmp_path / "RealData" / "ensemble"
    d.mkdir(parents=True)
    for name, n in (("Haberman", 50), ("Haberman_test", 10)):
        pd.DataFrame({"C1": rng.randint(30, 80, n), "C2": rng.randint(50, 70, n), "class": rng.randint(0, 2, n)}).to_csv(
            d / f"{name}.csv", index=False)
    return tmp_path / "RealData"


def _cfg(tmp_path, **over):
    return {"runs_dir": str(tmp_path / "runs"), **over}


def _group_setup(tmp_path):
    bundle = _group_bundle()
    splits = tmp_path / "group_splits"
    save_split(create_split(bundle, seed=3), out_dir=splits)
    return bundle, splits


# ---- flags and seeds --------------------------------------------------------------------------------------------

def test_flags_default_to_false_and_must_be_booleans():
    flags = resolve_ensemble_flags({})
    assert (flags.author_dataset, flags.independent_init, flags.independent_split) == (False, False, False)
    assert flags.as_record() == {}
    assert resolve_ensemble_flags({"independent_init": True}).as_record() == {"independent_init": True}
    for bad in ("yes", 1, None, "true"):
        with pytest.raises(ConfigError, match="must be true or false"):
            resolve_ensemble_flags({"author_dataset": bad})


def test_member_seeds_follow_the_gap_analysis_scripts():
    assert member_init_seed(0, 0) == 5000 and member_init_seed(2, 5) == 5205
    assert member_split_seed(0, 0) == 1 and member_split_seed(2, 5) == 2006
    assert MEMBER_ORDER[0] == "no_curriculum"  # shared by both ensembles, so it must be member 0 in both


# ---- planning, group dataset ---------------------------------------------------------------------------------------

def test_no_flags_means_one_shared_split_and_init(tmp_path):
    bundle, splits = _group_setup(tmp_path)
    base, plans = plan_ensemble_members(_cfg(tmp_path), bundle, "ddcl_6strategy", 3, tmp_path / "runs", splits)
    assert base == splits and [p.strategy for p in plans] == ENSEMBLE_MEMBERS["ddcl_6strategy"]
    assert all(p.splits_dir == splits and p.init_seed is None and p.extra_fields == {} for p in plans)


def test_independent_init_gives_every_member_its_own_seed_but_shares_the_split(tmp_path):
    bundle, splits = _group_setup(tmp_path)
    _, plans = plan_ensemble_members(_cfg(tmp_path, independent_init=True), bundle, "ddcl_6strategy", 3, tmp_path / "runs", splits)
    assert [p.init_seed for p in plans] == [5300 + k for k in range(6)]
    assert all(p.splits_dir == splits for p in plans)


def test_independent_split_redraws_validation_only(tmp_path):
    bundle, splits = _group_setup(tmp_path)
    cfg = _cfg(tmp_path, independent_split=True)
    base_dir, plans = plan_ensemble_members(cfg, bundle, "ddcl_6strategy", 3, tmp_path / "runs", splits)
    base = load_split(splits / "toy" / "seed_3.json", bundle=bundle)
    members = [load_split(p.splits_dir / "toy" / "seed_3.json", bundle=bundle) for p in plans]

    assert base_dir == splits and len({str(p.splits_dir) for p in plans}) == 6
    assert all(m.test_ids == base.test_ids for m in members)                      # same test set for every member
    assert all(set(m.train_ids) | set(m.validation_ids) == set(base.train_ids) | set(base.validation_ids) for m in members)
    assert all(len(m.validation_ids) == len(base.validation_ids) for m in members)
    assert len({tuple(sorted(m.validation_ids)) for m in members}) > 1             # validation really differs
    assert all(m.class_counts["validation"].keys() == base.class_counts["validation"].keys() for m in members)  # stratified
    assert all(p.extra_fields == {"independent_split": True, "member_split_seed": member_split_seed(3, k)}
               for k, p in enumerate(plans))


def test_independent_split_is_deterministic(tmp_path):
    bundle, splits = _group_setup(tmp_path)
    base = load_split(splits / "toy" / "seed_3.json", bundle=bundle)
    a = redraw_stratified_validation(base, bundle, 7)
    b = redraw_stratified_validation(base, bundle, 7)
    c = redraw_stratified_validation(base, bundle, 8)
    assert a == b and a.validation_ids != c.validation_ids


def test_standard_ensemble_uses_the_same_member_as_the_six_strategy_ensemble(tmp_path):
    bundle, splits = _group_setup(tmp_path)
    cfg = _cfg(tmp_path, independent_init=True, independent_split=True)
    _, six = plan_ensemble_members(cfg, bundle, "ddcl_6strategy", 3, tmp_path / "runs", splits)
    _, std = plan_ensemble_members(cfg, bundle, "standard_nn_svm", 3, tmp_path / "runs", splits)
    assert [p.strategy for p in std] == ["no_curriculum"]
    assert (std[0].splits_dir, std[0].init_seed, std[0].extra_fields) == (six[0].splits_dir, six[0].init_seed, six[0].extra_fields)


# ---- author dataset -----------------------------------------------------------------------------------------------

def test_author_bundle_keeps_train_then_test_file_with_separate_ids(author_dir):
    bundle = load_author_bundle("haberman", author_dir)
    assert len(bundle.frame) == 60 and n_train_file_rows(bundle) == 50
    assert bundle.row_ids[0] == "tr:00000" and bundle.row_ids[-1] == "te:00009"
    assert bundle.feature_columns == ["C1", "C2"] and bundle.data_revision == "author_ensemble_files"


def test_author_split_is_the_authors_protocol(author_dir):
    bundle = load_author_bundle("haberman", author_dir)
    split = make_author_split(bundle, seed=4)
    assert len(split.validation_ids) == 10 and len(split.train_ids) == 40          # 20% of the 50-row train file
    assert all(i.startswith("te:") for i in split.test_ids) and len(split.test_ids) == 10
    assert all(i.startswith("tr:") for i in split.train_ids + split.validation_ids)
    assert split.train_ids == sorted(split.train_ids)                              # train keeps file order
    assert make_author_split(bundle, 4) == split
    assert make_author_split(bundle, 5).validation_ids != split.validation_ids


def test_author_plan_writes_its_own_base_split_and_independent_member_splits(tmp_path, author_dir):
    bundle = load_author_bundle("haberman", author_dir)
    runs = tmp_path / "runs"
    cfg = _cfg(tmp_path, author_dataset=True, independent_split=True, independent_init=True)
    base_dir, plans = plan_ensemble_members(cfg, bundle, "ddcl_6strategy", 2, runs, tmp_path / "unused")
    assert base_dir == runs / "splits" / "base"
    base = load_split(base_dir / "haberman" / "seed_2.json", bundle=bundle)
    assert base == make_author_split(bundle, 2)
    members = [load_split(p.splits_dir / "haberman" / "seed_2.json", bundle=bundle) for p in plans]
    assert all(m.test_ids == base.test_ids for m in members)
    assert len({tuple(m.validation_ids) for m in members}) > 1
    expected_k3 = make_author_split(bundle, member_split_seed(2, 3))
    assert members[3].validation_ids == expected_k3.validation_ids and members[3].train_ids == expected_k3.train_ids


# ---- validation -----------------------------------------------------------------------------------------------------

@pytest.fixture
def release_dir(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"datasets": {"haberman": {}, "pima": {}, "banknote": {}}}), encoding="utf-8")
    return tmp_path


def _valid(tmp_path, **over):
    return {"datasets": ["haberman"], "ensembles": ["ddcl_6strategy", "standard_nn_svm"], "seeds": [0],
            "runs_dir": str(tmp_path / "runs"), **over}


def test_valid_config_passes(tmp_path, release_dir, author_dir):
    validate_ensemble_config(_valid(tmp_path), release_dir=release_dir)
    validate_ensemble_config(_valid(tmp_path, author_dataset=True, author_data_dir=str(author_dir)), release_dir=release_dir)


def test_errors_are_reported_together(tmp_path, release_dir, author_dir):
    cfg = _valid(tmp_path, datasets=["pima", "bankknote"], ensembles=["ddcl_6strategy", "nope"], independent_init="yes",
                 author_dataset=True, author_data_dir=str(author_dir))
    with pytest.raises(ConfigError) as exc:
        validate_ensemble_config(cfg, release_dir=release_dir)
    message = str(exc.value)
    assert "Unknown ensemble 'nope'" in message
    assert "'independent_init' must be true or false" in message
    assert "Unknown dataset 'bankknote'" in message


def test_author_dataset_needs_an_author_file_for_every_dataset(tmp_path, release_dir, author_dir):
    cfg = _valid(tmp_path, datasets=["haberman", "banknote"], author_dataset=True, author_data_dir=str(author_dir))
    with pytest.raises(ConfigError, match="'banknote' has no author ensemble file"):
        validate_ensemble_config(cfg, release_dir=release_dir)
    cfg = _valid(tmp_path, author_dataset=True, author_data_dir=str(author_dir / "missing"))
    with pytest.raises(ConfigError, match="Author dataset file not found"):
        validate_ensemble_config(cfg, release_dir=release_dir)


def _fake_member(runs, dataset, strategy, seed, **saved):
    d = runs / "members" / f"{dataset}_{strategy}_s{seed}"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "resolved_config.json").write_text(json.dumps({"data_revision": "abc", **saved}), encoding="utf-8")


def test_changing_a_flag_with_the_same_runs_dir_is_rejected(tmp_path):
    runs = tmp_path / "runs"
    _fake_member(runs, "haberman", "ddcl_point", 0)
    cfg = _valid(tmp_path)
    assert find_ensemble_conflicts(cfg) == []
    assert "init_seed" in find_ensemble_conflicts({**cfg, "independent_init": True})[0]
    assert "independent_split" in find_ensemble_conflicts({**cfg, "independent_split": True})[0]
    assert "author_dataset" in find_ensemble_conflicts({**cfg, "author_dataset": True})[0]


def test_members_made_with_flags_match_the_same_flags(tmp_path):
    runs = tmp_path / "runs"
    _fake_member(runs, "haberman", "ddcl_point", 1, init_seed=member_init_seed(1, MEMBER_ORDER.index("ddcl_point")),
                 independent_split=True, data_revision="author_ensemble_files")
    cfg = _valid(tmp_path, seeds=[1], independent_init=True, independent_split=True, author_dataset=True)
    assert find_ensemble_conflicts(cfg) == []
    assert "init_seed" in find_ensemble_conflicts({**cfg, "independent_init": False})[0]
