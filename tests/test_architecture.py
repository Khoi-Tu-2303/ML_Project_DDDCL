"""Architecture config files (configs/architecture/*.yaml) and the models built from them."""

import json
from pathlib import Path

import pytest
import torch.nn as nn
import yaml

import dddcl.runner as R
from dddcl.errors import ConfigError
from dddcl.models.architecture import DEFAULT_LAYERS, layers_for_dataset, load_architecture
from dddcl.models.mlp import LayerSpec, MLPClassifier, create_layerwise_mlp

ROOT = Path(__file__).resolve().parents[1]
ALL_DATASETS = [
    "haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer",
    "clean1", "liver", "pima", "optical_digits", "isolet",
]


def _write(tmp_path, data):
    p = tmp_path / "arch.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def _valid(**per_dataset):
    return {"name": "t", "type": "mlp", "per_dataset": per_dataset}


@pytest.mark.parametrize("name", ["default", "author"])
def test_shipped_architecture_files_cover_every_dataset(name):
    arch = load_architecture(ROOT / "configs" / "architecture" / f"{name}.yaml")
    assert sorted(arch["per_dataset"]) == sorted(ALL_DATASETS)


def test_default_architecture_is_the_legacy_default_network():
    arch = load_architecture(ROOT / "configs" / "architecture" / "default.yaml")
    for dataset in ALL_DATASETS:
        assert tuple(layers_for_dataset(arch, dataset)) == DEFAULT_LAYERS


def test_default_architecture_matches_legacy_mlp_exactly():
    legacy = MLPClassifier(input_dim=7, num_classes=3, hidden_dims=(64, 32), dropout_rate=0.0, seed=5)
    built = create_layerwise_mlp(7, 3, DEFAULT_LAYERS, seed=5)
    assert [type(m) for m in built.network] == [type(m) for m in legacy.network]
    for a, b in zip(built.parameters(), legacy.parameters()):
        assert a.shape == b.shape and (a == b).all()


def test_dropout_is_per_layer_and_follows_that_layers_activation():
    layers = [LayerSpec(8, "relu", 0.0), LayerSpec(6, "tanh", 0.3), LayerSpec(4, "relu", 0.0)]
    net = create_layerwise_mlp(5, 2, layers, seed=0).network
    kinds = [type(m).__name__ for m in net]
    assert kinds == ["Linear", "ReLU", "Linear", "Tanh", "Dropout", "Linear", "ReLU", "Linear"]
    assert [m.p for m in net if isinstance(m, nn.Dropout)] == [0.3]


def test_author_dropout_is_a_single_layer_right_before_the_output():
    arch = load_architecture(ROOT / "configs" / "architecture" / "author.yaml")
    for dataset in ALL_DATASETS:
        net = create_layerwise_mlp(4, 2, layers_for_dataset(arch, dataset), seed=0).network
        drops = [i for i, m in enumerate(net) if isinstance(m, nn.Dropout)]
        assert len(drops) <= 1
        if drops:
            assert drops[0] == len(net) - 2  # Dropout, then the output Linear


def test_missing_dataset_lists_available_ones(tmp_path):
    arch = load_architecture(_write(tmp_path, _valid(haberman={"layers": [{"units": 4, "activation": "relu", "dropout": 0.0}]})))
    with pytest.raises(ConfigError, match=r"no entry for dataset 'pima'.*haberman"):
        layers_for_dataset(arch, "pima")


@pytest.mark.parametrize(
    "layer, message",
    [
        ({"units": 0, "activation": "relu", "dropout": 0.0}, "units must be a positive integer"),
        ({"units": 4, "activation": "swish", "dropout": 0.0}, "unknown activation"),
        ({"units": 4, "activation": "relu", "dropout": 1.0}, "dropout must be a number in"),
        ({"units": 4, "activation": "relu"}, "missing"),
        ({"units": 4, "activation": "relu", "dropout": 0.0, "bias": False}, "unknown"),
    ],
)
def test_invalid_layer_is_rejected(tmp_path, layer, message):
    with pytest.raises(ConfigError, match=message):
        load_architecture(_write(tmp_path, _valid(haberman={"layers": [layer]})))


def test_unknown_top_level_key_and_missing_file(tmp_path):
    data = _valid(haberman={"layers": [{"units": 4, "activation": "relu", "dropout": 0.0}]})
    data["dropout"] = {"rate": 0.1}
    with pytest.raises(ConfigError, match="unknown top-level keys"):
        load_architecture(_write(tmp_path, data))
    with pytest.raises(ConfigError, match="not found"):
        load_architecture(tmp_path / "nope.yaml")


def test_matrix_validation_checks_architecture_covers_the_datasets(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "manifest.json").write_text(json.dumps({"datasets": {"haberman": {}, "pima": {}}}), encoding="utf-8")
    arch = _write(tmp_path, _valid(haberman={"layers": [{"units": 4, "activation": "relu", "dropout": 0.0}]}))
    cfg = {"datasets": ["haberman", "pima"], "strategies": ["no_curriculum"], "seeds": [0], "architecture": str(arch)}
    with pytest.raises(ConfigError, match="no entry for dataset 'pima'"):
        R.validate_matrix_config(cfg, release_dir=release)
    cfg["architecture"] = str(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="not found"):
        R.validate_matrix_config(cfg, release_dir=release)


@pytest.mark.skipif(
    not (ROOT / "hf_release" / "manifest.json").is_file() or not (ROOT / "outputs" / "splits").is_dir(),
    reason="needs the local dataset release and generated splits",
)
def test_patched_model_factory_with_architecture_key_fails_loudly(tmp_path, monkeypatch):
    cfg = {
        "epochs": 1, "architecture": str(ROOT / "configs" / "architecture" / "default.yaml"),
        "tracking": {"mode": "disabled"},
    }
    monkeypatch.setattr(R, "create_mlp_model", lambda *a, **k: None)
    with pytest.raises(ConfigError, match="silently ignored"):
        R.execute_single_run(
            cfg, "haberman", "no_curriculum", 0, runs_dir=tmp_path,
            splits_dir=ROOT / "outputs" / "splits", release_dir=ROOT / "hf_release",
        )
