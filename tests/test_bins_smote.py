"""`bins` (n_levels, kde_grid_points) and `smote` (method, k_neighbors, bins_ratio, classes, target) config sections."""

import json

import numpy as np
import pytest

import dddcl.runner as R
from dddcl.curriculum.geometry import compute_geometry
from dddcl.curriculum.partition import PartitionResult, kde_level_partition, partition_by_class
from dddcl.curriculum.resample import SmoteSettings, resample_curriculum_bins
from dddcl.errors import ConfigError


# ---- config sections ----------------------------------------------------------------------------------------------

def test_bins_defaults_match_what_the_runner_hard_coded_before():
    assert R.resolve_bins_settings(None) == (5, 1000)
    assert R.resolve_bins_settings({"n_levels": 6}) == (6, 1000)
    assert R.resolve_bins_settings({"kde_grid_points": 200}) == (5, 200)


@pytest.mark.parametrize(
    "bins, message",
    [
        ({"n_levelz": 5}, "Unknown bins key 'n_levelz'.*Did you mean 'n_levels'"),
        ({"n_levels": 0}, "bins.n_levels must be an integer >= 1"),
        ({"n_levels": 5.5}, "bins.n_levels must be an integer >= 1"),
        ({"kde_grid_points": 3}, "bins.kde_grid_points must be an integer >= 10"),
        ({"n_levels": True}, "bins.n_levels must be an integer >= 1"),
    ],
)
def test_invalid_bins_are_reported(bins, message):
    with pytest.raises(ConfigError, match=message):
        R.resolve_bins_settings(bins)


def test_smote_is_off_unless_enabled():
    assert R.resolve_smote_settings({}) is None
    assert R.resolve_smote_settings({"smote": {"enabled": False, "method": "smote"}}) is None


def test_smote_enabled_with_defaults_is_the_groups_oversampling():
    assert R.resolve_smote_settings({"smote": {"enabled": True}}) == SmoteSettings(
        method="smote", k_neighbors=3, bins_ratio=1.0, classes="all_minority", target="majority")


def test_smote_authors_settings():
    s = R.resolve_smote_settings({"smote": {"enabled": True, "bins_ratio": 0.5, "classes": "lowest"}})
    assert (s.bins_ratio, s.classes, s.target, s.k_neighbors, s.method) == (0.5, "lowest", "majority", 3, "smote")


@pytest.mark.parametrize(
    "smote, message",
    [
        ({"enabled": "yes"}, "smote.enabled must be true or false"),
        ({"enabled": True, "method": "smoth"}, "Unknown smote.method 'smoth'.*Did you mean 'smote'"),
        ({"enabled": True, "k_neighbors": 0}, "smote.k_neighbors must be an integer >= 1"),
        ({"enabled": True, "bins_ratio": 0}, r"smote.bins_ratio must be a number in \(0, 1\]"),
        ({"enabled": True, "bins_ratio": 1.5}, r"smote.bins_ratio must be a number in \(0, 1\]"),
        ({"enabled": True, "classes": "lowset"}, "Unknown smote.classes 'lowset'.*Did you mean 'lowest'"),
        ({"enabled": True, "target": 2}, "smote.target must be 'majority' or a number in"),
        ({"enabled": True, "target": "all"}, "smote.target must be 'majority' or a number in"),
        ({"enabled": True, "sampling_strategy": "auto"}, "Unknown smote key 'sampling_strategy'"),
    ],
)
def test_invalid_smote_values_are_reported(smote, message):
    with pytest.raises(ConfigError, match=message):
        R.resolve_smote_settings({"smote": smote})


# ---- what is recorded in a run ------------------------------------------------------------------------------------

def test_defaults_add_nothing_to_the_run_so_old_fingerprints_hold():
    for strategy in ("no_curriculum", "ddcl_density", "sp_ddcl_point"):
        fields = R.resolve_run_settings({}, "haberman", strategy)["fields"]
        assert "smote_policy" not in fields and "bins" not in fields and "smote" not in fields
        same = R.resolve_run_settings({"bins": {"n_levels": 5, "kde_grid_points": 1000}, "smote": {"enabled": False}},
                                      "haberman", strategy)["fields"]
        assert same == fields


def test_bins_are_recorded_only_where_they_matter():
    cfg = {"bins": {"n_levels": 6}}
    assert R.resolve_run_settings(cfg, "haberman", "ddcl_density")["fields"]["bins"] == {"n_levels": 6, "kde_grid_points": 1000}
    assert R.resolve_run_settings(cfg, "haberman", "sp_ddcl_density")["fields"]["bins"]["n_levels"] == 6
    for strategy in ("no_curriculum", "ddcl_point", "self_paced", "sp_ddcl_point"):
        assert "bins" not in R.resolve_run_settings(cfg, "haberman", strategy)["fields"]
    # with oversampling the bins matter for every strategy
    both = {**cfg, "smote": {"enabled": True}}
    assert R.resolve_run_settings(both, "haberman", "ddcl_point")["fields"]["bins"]["n_levels"] == 6


def test_smote_parameters_are_recorded_when_enabled():
    fields = R.resolve_run_settings({"smote": {"enabled": True, "classes": "lowest"}}, "haberman", "ddcl_point")["fields"]
    assert "smote_policy" not in fields
    assert fields["smote"] == {"method": "smote", "k_neighbors": 3, "bins_ratio": 1.0, "classes": "lowest", "target": "majority"}


def test_changing_bins_or_smote_with_the_same_runs_dir_is_rejected(tmp_path):
    runs = tmp_path / "runs"
    for strategy in ("ddcl_density", "ddcl_point"):
        d = runs / f"haberman_{strategy}_s0"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        (d / "resolved_config.json").write_text(json.dumps(R.resolve_run_settings({}, "haberman", strategy)["fields"]), encoding="utf-8")
    cfg = {"datasets": ["haberman"], "seeds": [0], "runs_dir": str(runs)}
    assert R.find_run_conflicts({**cfg, "strategies": ["ddcl_point"], "bins": {"n_levels": 6}}) == []   # point ignores bins
    assert "bins" in R.find_run_conflicts({**cfg, "strategies": ["ddcl_density"], "bins": {"n_levels": 6}})[0]
    assert "smote" in R.find_run_conflicts({**cfg, "strategies": ["ddcl_point"], "smote": {"enabled": True}})[0]


# ---- partition ----------------------------------------------------------------------------------------------------

def test_kde_grid_points_reaches_the_partition():
    rng = np.random.RandomState(0)
    d = np.abs(rng.randn(300)) / 20
    y = np.zeros(300, dtype=int)
    coarse = partition_by_class(d, y, n_levels=5, grid_points=20)
    fine = partition_by_class(d, y, n_levels=5, grid_points=1000)
    default = partition_by_class(d, y, n_levels=5)
    assert default.boundaries == fine.boundaries
    assert coarse.boundaries != fine.boundaries
    assert np.array_equal(default.bin_assignments, partition_by_class(d, y, 5, 1000).bin_assignments)
    assert kde_level_partition(d, n_levels=5, grid_points=1000)[0] == fine.boundaries[0]


# ---- oversampling -------------------------------------------------------------------------------------------------

def _toy(counts_per_bin, seed=0):
    """Rows grouped in bins; counts_per_bin = {bin: {class: n}}. Features are 2-D Gaussians shifted per class."""
    rng = np.random.RandomState(seed)
    X, y, bins = [], [], []
    for b, counts in counts_per_bin.items():
        for c, n in counts.items():
            X.append(rng.randn(n, 2) + 4 * c)
            y += [c] * n
            bins += [b] * n
    X, y, bins = np.vstack(X), np.array(y), np.array(bins)
    geom = compute_geometry(X, y)
    ids = [f"r{i}" for i in range(len(y))]
    return dict(X_raw=X, y=y, sample_ids=ids, bin_assignments=bins, normalized_distances=geom.normalized_distances,
                centroids=geom.centroids, class_norms=geom.class_norms, dataset_id="toy", seed=0)


def _class_counts(res, bin_id):
    mask = res.bin_assignments == bin_id
    return {int(c): int(n) for c, n in zip(*np.unique(res.y[mask], return_counts=True))}


def test_target_majority_all_minority_raises_every_smaller_class_to_the_largest():
    res = resample_curriculum_bins(**_toy({0: {0: 20, 1: 10, 2: 5}}), settings=SmoteSettings())
    assert _class_counts(res, 0) == {0: 20, 1: 20, 2: 20}
    assert res.n_synthetic == 25 and all(i.startswith("synth_") for i in res.sample_ids[-25:])


def test_classes_lowest_only_grows_the_smallest_class():
    res = resample_curriculum_bins(**_toy({0: {0: 20, 1: 10, 2: 5}}), settings=SmoteSettings(classes="lowest"))
    assert _class_counts(res, 0) == {0: 20, 1: 10, 2: 20}


def test_target_ratio_raises_classes_only_to_that_share_of_the_largest():
    res = resample_curriculum_bins(**_toy({0: {0: 20, 1: 10, 2: 5}}), settings=SmoteSettings(target=0.5))
    assert _class_counts(res, 0) == {0: 20, 1: 10, 2: 10}          # class 1 is already at 50%, left alone
    res = resample_curriculum_bins(**_toy({0: {0: 20, 1: 10, 2: 5}}), settings=SmoteSettings(target=0.75))
    assert _class_counts(res, 0) == {0: 20, 1: 15, 2: 15}


def test_a_class_needs_more_than_k_samples_to_be_grown():
    data = _toy({0: {0: 20, 1: 3}})
    res = resample_curriculum_bins(**data, settings=SmoteSettings(k_neighbors=3))
    assert res.n_synthetic == 0 and res.resampling_report["bin_details"][0]["status"] == "insufficient_samples_for_k3"
    assert resample_curriculum_bins(**data, settings=SmoteSettings(k_neighbors=2)).n_synthetic == 17


def test_bins_ratio_takes_the_smallest_candidate_bins_first():
    data = _toy({0: {0: 20, 1: 10}, 1: {0: 8, 1: 5}, 2: {0: 30, 1: 12}})          # totals 30, 13, 42
    full = resample_curriculum_bins(**data, settings=SmoteSettings(bins_ratio=1.0))
    assert {d["bin"] for d in full.resampling_report["bin_details"] if d["status"] == "smote_applied"} == {0, 1, 2}
    half = resample_curriculum_bins(**data, settings=SmoteSettings(bins_ratio=0.5))   # int(3 * 0.5) = 1 bin: the smallest
    applied = {d["bin"] for d in half.resampling_report["bin_details"] if d["status"] == "smote_applied"}
    assert applied == {1}
    assert [d["status"] for d in half.resampling_report["bin_details"] if d["bin"] != 1] == ["not_selected_by_bins_ratio"] * 2
    two_thirds = resample_curriculum_bins(**data, settings=SmoteSettings(bins_ratio=0.67))   # int(3 * 0.67) = 2 bins
    assert {d["bin"] for d in two_thirds.resampling_report["bin_details"] if d["status"] == "smote_applied"} == {0, 1}


def test_bins_without_a_class_above_k_are_not_candidates_for_the_ratio():
    data = _toy({0: {0: 3, 1: 2}, 1: {0: 20, 1: 10}, 2: {0: 30, 1: 12}})           # bin 0 has no class > 3
    res = resample_curriculum_bins(**data, settings=SmoteSettings(bins_ratio=0.5))  # candidates 1, 2 -> 1 bin: bin 1
    assert {d["bin"] for d in res.resampling_report["bin_details"] if d["status"] == "smote_applied"} == {1}


def test_unsupported_methods_are_rejected():
    for method in ("random", "borderline_smote"):
        with pytest.raises(ConfigError, match=f"Unknown smote.method '{method}'"):
            R.resolve_smote_settings({"smote": {"enabled": True, "method": method}})


def test_smote_reaches_the_target_and_is_reproducible():
    data = _toy({0: {0: 40, 1: 15}})
    a = resample_curriculum_bins(**data, settings=SmoteSettings())
    b = resample_curriculum_bins(**data, settings=SmoteSettings())
    assert _class_counts(a, 0)[1] == 40
    assert np.array_equal(a.X, b.X) and a.sample_ids == b.sample_ids


def test_new_samples_get_their_distance_to_the_class_centroid():
    data = _toy({0: {0: 20, 1: 10}})
    res = resample_curriculum_bins(**data, settings=SmoteSettings())
    n = len(data["y"])
    assert res.normalized_distances[n:].max() < 2 * data["normalized_distances"].max()
    for i in range(n, len(res.y)):
        c = int(res.y[i])
        expected = np.linalg.norm(res.X[i] - data["centroids"][c]) / data["class_norms"][c]
        assert res.normalized_distances[i] == pytest.approx(expected)


def test_the_training_matrix_has_the_new_rows_scaled_like_the_train_set():
    from sklearn.preprocessing import StandardScaler

    data = _toy({0: {0: 20, 1: 10}})
    raw = data["X_raw"].astype(np.float32)
    scaler = StandardScaler().fit(raw)
    scaled = scaler.transform(raw).astype(np.float32)
    ids = data["sample_ids"]
    curr, X, y, out_ids = R.prepare_curriculum_for_run(
        scaled, raw, data["y"], ids, "toy", "no_curriculum", 0,
        smote_settings=SmoteSettings(), scale=scaler.transform,
    )
    n = len(ids)
    assert len(X) == len(y) == len(out_ids) > n
    assert np.array_equal(X[:n], scaled)                                   # real rows untouched
    geom = compute_geometry(raw, data["y"])                                # the same steps the runner takes
    part = partition_by_class(geom.normalized_distances, data["y"], n_levels=5)
    plain = resample_curriculum_bins(
        X_raw=raw, y=data["y"], sample_ids=ids, bin_assignments=part.bin_assignments,
        normalized_distances=geom.normalized_distances, centroids=geom.centroids, class_norms=geom.class_norms,
        dataset_id="toy", seed=0, settings=SmoteSettings(),
    )
    assert len(plain.y) == len(y)
    assert np.allclose(X[n:], scaler.transform(plain.X[n:]), atol=1e-5)    # new rows: SMOTE on raw, then scaled


def test_density_bin_order_is_the_same_with_and_without_smote(monkeypatch):
    data = _toy({0: {0: 6, 1: 6}, 1: {0: 7, 1: 4}})
    # Fix KDE's output so real SMOTE grows bin 1 from 11 to 14 rows, past bin 0's 12.
    partition = PartitionResult(
        boundaries={0: [0.0, 0.1, 1.0], 1: [0.0, 0.1, 1.0]},
        bin_assignments=data["bin_assignments"],
        n_bins_per_class={0: 2, 1: 2},
        fallback_classes=[],
    )
    monkeypatch.setattr(R, "partition_by_class", lambda *args, **kwargs: partition)
    raw = data["X_raw"]
    args = (raw, raw, data["y"], data["sample_ids"], "toy", "ddcl_density", 0)

    without_smote, *_ = R.prepare_curriculum_for_run(*args)
    with_smote, X, y, ids = R.prepare_curriculum_for_run(*args, smote_settings=SmoteSettings())

    assert len(X) == len(y) == len(ids) == 26
    assert set(with_smote.ordered_train_ids) == set(ids)
    assert [with_smote.group_ids[sid] for sid in with_smote.ordered_train_ids] == [0] * 12 + [1] * 14
    real_order = [sid for sid in with_smote.ordered_train_ids if sid in without_smote.group_ids]
    assert real_order == without_smote.ordered_train_ids


def test_oversampling_does_not_change_the_order_of_the_density_bins():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.randn(120, 3), rng.randn(60, 3) + 3]).astype(np.float32)
    y = np.array([0] * 120 + [1] * 60)
    ids = [f"r{i}" for i in range(len(y))]

    def run(smote):
        curr, _, _, out_ids = R.prepare_curriculum_for_run(X, X, y, ids, "toy", "ddcl_density", 0, smote_settings=smote)
        bins_in_order = list(dict.fromkeys(curr.group_ids[i] for i in curr.ordered_train_ids))
        return bins_in_order, curr, out_ids

    plain_bins, plain, _ = run(None)
    smote_bins, over, out_ids = run(SmoteSettings())
    assert len(out_ids) > len(ids)                                          # oversampling did add rows
    assert smote_bins == plain_bins
    assert [i for i in over.ordered_train_ids if not i.startswith("synth_")] == plain.ordered_train_ids


def test_report_lists_before_and_after_and_the_settings():
    res = resample_curriculum_bins(**_toy({0: {0: 20, 1: 10}}), settings=SmoteSettings(classes="lowest"))
    detail = res.resampling_report["bin_details"][0]
    assert detail["before"] == {0: 20, 1: 10} and detail["after"] == {0: 20, 1: 20}
    assert res.resampling_report["settings"]["classes"] == "lowest"


def test_without_settings_the_data_is_returned_unchanged():
    data = _toy({0: {0: 20, 1: 10}})
    res = resample_curriculum_bins(**data, settings=None)
    assert res.n_synthetic == 0 and len(res.y) == len(data["y"]) and res.resampling_report["policy"] == "none"
