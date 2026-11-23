"""voting.tie_break and standard_ensemble.* of the ensemble config."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dddcl.ensemble import evaluate_standard_paper_baseline, hard_voting_with_tie_break, prepare_svm_inputs
from dddcl.ensemble import (
    StandardSettings,
    ensemble_members,
    find_ensemble_conflicts,
    resolve_standard_settings,
    resolve_tie_break,
    validate_ensemble_config,
)
from dddcl.errors import ConfigError
from dddcl.tracking import ENSEMBLE_RUN_FIELDS


# ---- tie rule ---------------------------------------------------------------------------------------------------

def test_tie_rules_differ_only_when_the_prior_prefers_the_larger_label():
    votes = np.array([[0, 1], [1, 1], [0, 0]])
    prior = {0: 10, 1: 50}  # class 1 is the majority
    by_prior, ties_p = hard_voting_with_tie_break(votes, train_class_prior=prior)
    by_label, ties_l = hard_voting_with_tie_break(votes, train_class_prior=prior, tie_break="smallest_label")
    assert by_prior.tolist() == [1, 1, 0] and by_label.tolist() == [0, 1, 0]
    assert ties_p == ties_l == 1


def test_default_tie_rule_is_unchanged_and_unknown_rule_is_rejected():
    votes = np.array([[0, 1]])
    assert hard_voting_with_tie_break(votes, {0: 5, 1: 9})[0].tolist() == [1]
    with pytest.raises(ValueError, match="Unknown tie_break"):
        hard_voting_with_tie_break(votes, tie_break="random")


def test_resolve_tie_break():
    assert resolve_tie_break({}) == "prior"
    assert resolve_tie_break({"voting": {"tie_break": "smallest_label"}}) == "smallest_label"
    for bad in ({"voting": {"tie_break": "coin"}}, {"voting": {"tiebreak": "prior"}}, {"voting": "prior"}):
        with pytest.raises(ConfigError):
            resolve_tie_break(bad)


# ---- standard ensemble settings -----------------------------------------------------------------------------------

def test_standard_defaults_are_the_groups_and_leave_no_record():
    s = resolve_standard_settings({})
    assert s == StandardSettings() and s.as_record() == {}
    assert s.svm_params() == {"C": 1.0, "kernel": "rbf", "gamma": "scale"}
    assert resolve_standard_settings({"standard_ensemble": {"nn_strategy": "no_curriculum", "svm": {"C": 1}}}).as_record() == {}


def test_standard_record_keeps_only_what_differs():
    cfg = {"standard_ensemble": {"nn_strategy": "ddcl_point", "svm": {"C": 10, "gamma": 0.5, "scaler": "minmax",
                                                                     "train_rows": "train_validation", "test_scaling": "test"}}}
    s = resolve_standard_settings(cfg)
    assert s.as_record() == {"nn_strategy": "ddcl_point", "C": 10.0, "gamma": 0.5, "scaler": "minmax",
                             "train_rows": "train_validation", "test_scaling": "test"}
    assert ensemble_members(cfg, "standard_nn_svm") == ["ddcl_point"]
    assert ensemble_members(cfg, "ddcl_6strategy")[0] == "no_curriculum" and len(ensemble_members(cfg, "ddcl_6strategy")) == 6


def test_standard_errors_are_reported_together():
    cfg = {"standard_ensemble": {"nn_strategy": "nope", "svm": {"C": 0, "kernel": "rbff", "gamma": "big", "scaler": "robust",
                                                                  "train_rows": "all", "test_scaling": "val", "extra": 1}}}
    with pytest.raises(ConfigError) as exc:
        resolve_standard_settings(cfg)
    message = str(exc.value)
    for fragment in ("svm key 'extra'", "nn_strategy 'nope'", "svm.C", "Did you mean 'rbf'", "svm.gamma", "svm.scaler",
                     "svm.train_rows", "svm.test_scaling"):
        assert fragment in message
    with pytest.raises(ConfigError, match="Unknown standard_ensemble key 'svm_c'"):
        resolve_standard_settings({"standard_ensemble": {"svm_c": 1}})


# ---- SVM inputs and the baseline --------------------------------------------------------------------------------

def _processed(seed=0):
    rng = np.random.RandomState(seed)
    raw = lambda n: rng.rand(n, 3) * [1, 10, 100]  # noqa: E731
    X_tr, X_va, X_te = raw(40), raw(10), raw(12)
    y = lambda n: (np.arange(n) % 2).astype(np.int64)  # noqa: E731
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_tr)
    f32 = lambda a: sc.transform(a).astype(np.float32)  # noqa: E731
    return SimpleNamespace(X_train_raw=X_tr, X_val_raw=X_va, X_test_raw=X_te, y_train=y(40), y_val=y(10), y_test=y(12),
                           X_train_scaled=f32(X_tr), X_val_scaled=f32(X_va), X_test_scaled=f32(X_te), scaler=sc)


def test_default_svm_inputs_are_the_networks_inputs():
    p = _processed()
    X_tr, y_tr, X_te = prepare_svm_inputs(p)
    assert X_tr is p.X_train_scaled and y_tr is p.y_train and X_te is p.X_test_scaled


def test_svm_inputs_follow_the_settings():
    p = _processed()
    X_tr, y_tr, X_te = prepare_svm_inputs(p, "minmax", "train_validation", "test")
    assert X_tr.shape == (50, 3) and len(y_tr) == 50
    assert X_tr.min() == 0 and X_tr.max() == pytest.approx(1)        # MinMax fitted on train + validation
    assert X_te.min() == 0 and X_te.max() == pytest.approx(1)        # test refitted on itself, as the authors do
    _, _, X_te_train_fit = prepare_svm_inputs(p, "minmax", "train_validation", "train")
    assert not np.allclose(X_te, X_te_train_fit)
    X_tr_std, _, _ = prepare_svm_inputs(p, "standard", "train_validation", "train")
    assert abs(float(X_tr_std.mean())) < 1e-4                         # StandardScaler refitted on train + validation


def _nn_file(tmp_path, ids, y_true, y_pred):
    path = tmp_path / "predictions.csv"
    rows = ["row_id,y_true,y_pred,prob_class_0,prob_class_1"] + [
        f"{i},{t},{p},{1 - p},{p}" for i, t, p in zip(ids, y_true, y_pred)]
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def test_baseline_tie_rule_and_svm_params(tmp_path):
    p = _processed()
    ids = [f"t{i}" for i in range(12)]
    nn = _nn_file(tmp_path, ids, p.y_test, [1] * 12)             # NN always says 1
    common = dict(processed_X_train=p.X_train_scaled, y_train=p.y_train, processed_X_test=p.X_test_scaled,
                  y_test=p.y_test, test_ids=ids, dataset_id="toy", seed=0, nn_prediction_file=nn)
    prior = evaluate_standard_paper_baseline(**common, prior_labels=np.array([1] * 9 + [0]))
    label = evaluate_standard_paper_baseline(**common, tie_break="smallest_label", prior_labels=np.array([1] * 9 + [0]))
    assert prior.member_ids == ["nn_no_curriculum", "svm_rbf"]
    assert prior.tie_count == label.tie_count > 0                          # SVM disagrees on some rows
    assert prior.metrics["accuracy"] != label.metrics["accuracy"]          # prior picks 1 (as the NN), label picks 0
    lin = evaluate_standard_paper_baseline(**common, svm_params={"kernel": "linear", "C": 5.0}, nn_strategy="ddcl_point")
    assert lin.member_ids == ["nn_ddcl_point", "svm_linear"]


# ---- validation and stale results --------------------------------------------------------------------------------

def _valid(tmp_path, **over):
    return {"datasets": ["haberman"], "ensembles": ["ddcl_6strategy", "standard_nn_svm"], "seeds": [0],
            "runs_dir": str(tmp_path / "runs"), **over}


@pytest.fixture
def release_dir(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"datasets": {"haberman": {}}}), encoding="utf-8")
    return tmp_path


def test_validation_reports_the_new_sections(tmp_path, release_dir):
    validate_ensemble_config(_valid(tmp_path, voting={"tie_break": "smallest_label"},
                                    standard_ensemble={"nn_strategy": "self_paced", "svm": {"C": 2}}), release_dir=release_dir)
    with pytest.raises(ConfigError) as exc:
        validate_ensemble_config(_valid(tmp_path, voting={"tie_break": "x"}, standard_ensemble={"svm": {"kernel": "y"}}),
                                 release_dir=release_dir)
    assert "voting.tie_break" in str(exc.value) and "svm.kernel" in str(exc.value)


def test_auto_tags_accept_the_new_fields():
    assert {"tie_break", "nn_strategy", "svm_c", "svm_kernel", "svm_gamma", "svm_scaler", "svm_train_rows",
            "svm_test_scaling"} <= set(ENSEMBLE_RUN_FIELDS)


def _fake_ensemble(runs, name, **saved):
    d = runs / name
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "resolved_config.json").write_text(json.dumps(saved), encoding="utf-8")


def test_changed_voting_or_standard_settings_with_the_same_runs_dir_are_rejected(tmp_path):
    runs = tmp_path / "runs"
    (runs / "members").mkdir(parents=True)
    _fake_ensemble(runs, "haberman_ddcl_6strategy_s0")
    _fake_ensemble(runs, "haberman_standard_nn_svm_s0", standard={"C": 10.0})
    cfg = _valid(tmp_path, standard_ensemble={"svm": {"C": 10}})
    assert find_ensemble_conflicts(cfg) == []
    assert "tie_break" in find_ensemble_conflicts({**cfg, "voting": {"tie_break": "smallest_label"}})[0]
    stale = find_ensemble_conflicts(_valid(tmp_path))
    assert len(stale) == 1 and "standard" in stale[0] and "haberman_standard_nn_svm_s0" in stale[0]
