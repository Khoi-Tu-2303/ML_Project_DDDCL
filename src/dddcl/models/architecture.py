"""Architecture config files (configs/architecture/*.yaml).

Schema::

    name: <str>
    type: mlp
    description: <str>            # optional
    per_dataset:
      <dataset_id>:
        layers:
          - {units: <int>, activation: relu|leaky_relu|tanh|gelu, dropout: <0 <= float < 1>}
          - ...

Dropout of a layer is applied after that layer's activation. The output layer (1 logit for binary,
C logits otherwise), the weight initialisation and the loss are decided by the code, not by this file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from ..errors import ConfigError
from .mlp import SUPPORTED_ACTIVATIONS, LayerSpec

DEFAULT_LAYERS: tuple[LayerSpec, ...] = (LayerSpec(64, "relu", 0.0), LayerSpec(32, "relu", 0.0))
"""The network the runner built before architecture files existed (MLP 64-32, ReLU, no dropout)."""

_TOP_KEYS = {"name", "type", "description", "per_dataset"}
_LAYER_KEYS = {"units", "activation", "dropout"}


def _parse_layer(raw: Any, where: str) -> LayerSpec:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where}: each layer must be a mapping with units/activation/dropout, got {raw!r}")
    unknown = sorted(set(raw) - _LAYER_KEYS)
    missing = sorted(_LAYER_KEYS - set(raw))
    if unknown or missing:
        raise ConfigError(f"{where}: layer keys must be exactly {sorted(_LAYER_KEYS)} (unknown: {unknown}, missing: {missing})")
    units, activation, dropout = raw["units"], raw["activation"], raw["dropout"]
    if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
        raise ConfigError(f"{where}: units must be a positive integer, got {units!r}")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ConfigError(f"{where}: unknown activation {activation!r}. Valid: {list(SUPPORTED_ACTIVATIONS)}")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0.0 <= dropout < 1.0:
        raise ConfigError(f"{where}: dropout must be a number in [0, 1), got {dropout!r}")
    return LayerSpec(units=units, activation=activation, dropout=float(dropout))


def load_architecture(path: str | Path) -> dict[str, Any]:
    """Read and validate an architecture file; return {"name", "path", "per_dataset": {id: [LayerSpec]}}."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Architecture file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{p}: expected a mapping at top level")
    unknown = sorted(set(raw) - _TOP_KEYS)
    if unknown:
        raise ConfigError(f"{p}: unknown top-level keys {unknown}. Valid: {sorted(_TOP_KEYS)}")
    if raw.get("type", "mlp") != "mlp":
        raise ConfigError(f"{p}: unsupported architecture type {raw.get('type')!r}. Valid: ['mlp']")
    per_dataset = raw.get("per_dataset")
    if not isinstance(per_dataset, Mapping) or not per_dataset:
        raise ConfigError(f"{p}: 'per_dataset' must be a non-empty mapping")

    parsed: dict[str, list[LayerSpec]] = {}
    for dataset_id, spec in per_dataset.items():
        where = f"{p} [{dataset_id}]"
        if not isinstance(spec, Mapping) or set(spec) != {"layers"}:
            raise ConfigError(f"{where}: expected exactly one key 'layers'")
        layers = spec["layers"]
        if not isinstance(layers, list) or not layers:
            raise ConfigError(f"{where}: 'layers' must be a non-empty list")
        parsed[str(dataset_id)] = [_parse_layer(layer, where) for layer in layers]
    return {"name": str(raw.get("name", p.stem)), "path": str(p), "per_dataset": parsed}


def layers_for_dataset(architecture: Mapping[str, Any], dataset_id: str) -> list[LayerSpec]:
    """Layer list for one dataset; ConfigError if the file has no entry for it."""
    per_dataset = architecture["per_dataset"]
    if dataset_id not in per_dataset:
        raise ConfigError(
            f"Architecture '{architecture['name']}' ({architecture['path']}) has no entry for dataset "
            f"'{dataset_id}'. Available: {sorted(per_dataset)}"
        )
    return per_dataset[dataset_id]


def architecture_record(name: str, layers: list[LayerSpec]) -> dict[str, Any]:
    """JSON-friendly description stored in a run's resolved_config (and therefore in its fingerprint)."""
    return {
        "name": name,
        "layers": [{"units": l.units, "activation": l.activation, "dropout": l.dropout} for l in layers],
    }
