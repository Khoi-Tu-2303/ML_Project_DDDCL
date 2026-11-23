"""Ensemble experiment settings: members, the three protocol flags, validation and per-member planning.

Flags (config keys of configs/ensemble.yaml), all booleans, all `false` by default = the group's own protocol:

  author_dataset    train/test = the authors' ensemble files (`<author_data_dir>/ensemble/<Name>[_test].csv`), validation =
                    20% random rows of the train file; otherwise the group's split of the HF dataset (config `split:`,
                    default stratified 70/20/10, drawn and cached under splits_dir when missing).
  independent_init  every member network gets its own weight-initialisation seed (the authors' code sets no seed at all);
                    otherwise all members of a seed start from the same weights. Curriculum order / SMOTE keep the shared seed.
  independent_split every member gets its own train/validation split (validation redrawn with a member seed);
                    otherwise all members share one split. The test set is never changed.

Voting and the Standard Ensemble (also all default = the group's protocol):

  voting.tie_break           prior | smallest_label    how a tie between classes is decided (both ensembles)
  standard_ensemble.nn_strategy   the single network of `standard_nn_svm` (one of the 6 strategies)
  standard_ensemble.svm      C, kernel, gamma, scaler, train_rows, test_scaling of its SVM (see StandardSettings)

See docs/21_ENSEMBLE_GAP.md and tools/experiment/e7_*.py, e8_*.py, e9_*.py, which first measured these factors.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..data.author_files import (
    AUTHOR_FILE_STEMS,
    AUTHOR_REVISION,
    author_file_paths,
    make_author_split,
)
from ..data.hf import DatasetBundle
from ..data.splits import (
    get_or_create_split,
    load_split,
    redraw_stratified_validation,
    resolve_split_spec,
    save_split,
    split_cache_dir,
)
from .voting import TIE_BREAKS
from ..errors import ConfigError

# Member networks (one single-model run each) that make up every ensemble.
ENSEMBLE_MEMBERS: dict[str, list[str]] = {
    "ddcl_6strategy": [
        "no_curriculum",
        "ddcl_density",
        "ddcl_point",
        "self_paced",
        "sp_ddcl_density",
        "sp_ddcl_point",
    ],
    "standard_nn_svm": ["no_curriculum"],
}
MEMBER_ORDER = ENSEMBLE_MEMBERS["ddcl_6strategy"]  # position k of a strategy; no_curriculum is always k = 0
FLAG_NAMES = ("author_dataset", "independent_init", "independent_split")


@dataclass(frozen=True)
class EnsembleFlags:
    author_dataset: bool = False
    independent_init: bool = False
    independent_split: bool = False

    def as_record(self) -> dict[str, bool]:
        """Only the flags that are on: runs made before the flags existed keep the same resolved_config."""
        return {name: True for name in FLAG_NAMES if getattr(self, name)}


def resolve_ensemble_flags(cfg: Mapping[str, Any]) -> EnsembleFlags:
    """Read the three boolean flags; ConfigError if one is not a real boolean."""
    values = {}
    for name in FLAG_NAMES:
        value = cfg.get(name, False)
        if not isinstance(value, bool):
            raise ConfigError(f"'{name}' must be true or false, got {value!r}")
        values[name] = value
    return EnsembleFlags(**values)


SVM_KERNELS = ("rbf", "linear", "poly", "sigmoid")
SVM_SCALERS = ("standard", "minmax")
SVM_TRAIN_ROWS = ("train", "train_validation")
SVM_TEST_SCALING = ("train", "test")
_STANDARD_KEYS = ("nn_strategy", "svm")
_SVM_KEYS = ("C", "kernel", "gamma", "scaler", "train_rows", "test_scaling")


@dataclass(frozen=True)
class StandardSettings:
    """Config section `standard_ensemble` (the `standard_nn_svm` ensemble). Defaults = the group's Standard Ensemble.

    nn_strategy   the network member; any strategy of MEMBER_ORDER (the paper does not say which one it used).
    C, kernel, gamma   SVC parameters (paper: C=1, RBF, gamma='scale').
    scaler        standard | minmax: feature scaler of the SVM (the authors use MinMax; the networks always use Standard).
    train_rows    train | train_validation: rows the SVM is fitted on (the authors: the whole train file).
    test_scaling  train | test: scaler of the test rows fitted on the SVM's train rows, or refitted on the test rows
                  (the authors; test-set leakage, kept only to reproduce their number).
    """

    nn_strategy: str = "no_curriculum"
    C: float = 1.0
    kernel: str = "rbf"
    gamma: str | float = "scale"
    scaler: str = "standard"
    train_rows: str = "train"
    test_scaling: str = "train"

    def svm_params(self) -> dict[str, Any]:
        return {"C": self.C, "kernel": self.kernel, "gamma": self.gamma}

    def as_record(self) -> dict[str, Any]:
        """Only the fields that differ from the default: runs made before these options keep the same resolved_config."""
        default = StandardSettings()
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if getattr(self, f.name) != getattr(default, f.name)}


def _hint(name: object, valid: tuple[str, ...]) -> str:
    close = difflib.get_close_matches(str(name), list(valid), n=1)
    return f" Did you mean '{close[0]}'?" if close else ""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def resolve_tie_break(cfg: Mapping[str, Any]) -> str:
    """`voting.tie_break` of the config (default `prior`); ConfigError on unknown keys or values."""
    voting = cfg.get("voting")
    if voting is None:
        return "prior"
    if not isinstance(voting, Mapping):
        raise ConfigError(f"'voting' must be a mapping, got {voting!r}")
    errors = [f"Unknown voting key '{k}'.{_hint(k, ('tie_break',))} Valid: ['tie_break']" for k in voting if k != "tie_break"]
    tie = voting.get("tie_break", "prior")
    if tie not in TIE_BREAKS:
        errors.append(f"Unknown voting.tie_break '{tie}'.{_hint(tie, TIE_BREAKS)} Valid: {list(TIE_BREAKS)}")
    if errors:
        raise ConfigError("\n  - ".join(errors))
    return str(tie)


def resolve_standard_settings(cfg: Mapping[str, Any]) -> StandardSettings:
    """`standard_ensemble` section as StandardSettings; ConfigError listing every unknown key / bad value."""
    section = cfg.get("standard_ensemble")
    if section is None:
        return StandardSettings()
    if not isinstance(section, Mapping):
        raise ConfigError(f"'standard_ensemble' must be a mapping, got {section!r}")
    errors = [f"Unknown standard_ensemble key '{k}'.{_hint(k, _STANDARD_KEYS)} Valid: {list(_STANDARD_KEYS)}"
              for k in section if k not in _STANDARD_KEYS]
    svm = section.get("svm") or {}
    if not isinstance(svm, Mapping):
        raise ConfigError(f"'standard_ensemble.svm' must be a mapping, got {svm!r}")
    errors += [f"Unknown standard_ensemble.svm key '{k}'.{_hint(k, _SVM_KEYS)} Valid: {list(_SVM_KEYS)}"
               for k in svm if k not in _SVM_KEYS]
    default = StandardSettings()
    nn = section.get("nn_strategy", default.nn_strategy)
    if nn not in MEMBER_ORDER:
        errors.append(f"Unknown standard_ensemble.nn_strategy '{nn}'.{_hint(nn, tuple(MEMBER_ORDER))} Valid: {MEMBER_ORDER}")
    c = svm.get("C", default.C)
    if not _is_number(c) or c <= 0:
        errors.append(f"standard_ensemble.svm.C must be a number > 0, got {c!r}")
    for key, valid in (("kernel", SVM_KERNELS), ("scaler", SVM_SCALERS), ("train_rows", SVM_TRAIN_ROWS),
                       ("test_scaling", SVM_TEST_SCALING)):
        value = svm.get(key, getattr(default, key))
        if value not in valid:
            errors.append(f"Unknown standard_ensemble.svm.{key} '{value}'.{_hint(value, valid)} Valid: {list(valid)}")
    gamma = svm.get("gamma", default.gamma)
    if not (gamma in ("scale", "auto") or (_is_number(gamma) and gamma > 0)):
        errors.append(f"standard_ensemble.svm.gamma must be 'scale', 'auto' or a number > 0, got {gamma!r}")
    if errors:
        raise ConfigError("\n  - ".join(errors))
    return StandardSettings(
        nn_strategy=str(nn), C=float(c), kernel=str(svm.get("kernel", default.kernel)),
        gamma=gamma if gamma in ("scale", "auto") else float(gamma), scaler=str(svm.get("scaler", default.scaler)),
        train_rows=str(svm.get("train_rows", default.train_rows)), test_scaling=str(svm.get("test_scaling", default.test_scaling)),
    )


def ensemble_members(cfg: Mapping[str, Any], ensemble: str) -> list[str]:
    """Member strategies of `ensemble`; the single network of `standard_nn_svm` is `standard_ensemble.nn_strategy`."""
    if ensemble == "standard_nn_svm":
        try:
            return [resolve_standard_settings(cfg).nn_strategy]
        except ConfigError:  # reported by validate_ensemble_config
            return list(ENSEMBLE_MEMBERS[ensemble])
    return list(ENSEMBLE_MEMBERS[ensemble])


def member_init_seed(seed: int, k: int) -> int:
    """Weight-initialisation seed of member `k` when `independent_init` is on (as in E8)."""
    return 5000 + 100 * seed + k


def member_split_seed(seed: int, k: int) -> int:
    """Seed used to redraw the validation split of member `k` when `independent_split` is on (as in E8)."""
    return 1000 * seed + k + 1


@dataclass(frozen=True)
class MemberPlan:
    strategy: str
    splits_dir: Path
    init_seed: int | None
    extra_fields: dict[str, Any]


def plan_ensemble_members(
    cfg: Mapping[str, Any],
    bundle: DatasetBundle,
    ensemble: str,
    seed: int,
    runs_dir: Path,
    group_splits_dir: Path,
) -> tuple[Path, list[MemberPlan]]:
    """Create the split files an ensemble needs and say, per member, which split / init seed it uses.

    Returns (base splits dir, member plans). The base split (its test ids and train class prior) is what the vote
    is evaluated against; with `independent_split` each member trains on its own redrawn train/validation split.
    """
    flags = resolve_ensemble_flags(cfg)
    dataset_id = bundle.dataset_id
    spec = resolve_split_spec(cfg.get("split"))
    if flags.author_dataset and not spec.is_default:
        raise ConfigError(
            "`author_dataset` uses the authors' own train/test files, so a custom `split:` (ratios / stratify) "
            "has no effect there; remove it or set it back to 0.7 / 0.2 / 0.1 / stratify true."
        )

    # `base_dir` / `splits_dir` are split *roots*: execute_single_run looks a split up in split_cache_dir(root, spec)
    if flags.author_dataset:
        base_dir = Path(runs_dir) / "splits" / "base"
        if not (split_cache_dir(base_dir, spec) / dataset_id / f"seed_{seed}.json").is_file():
            save_split(make_author_split(bundle, seed), out_dir=split_cache_dir(base_dir, spec))
        base = load_split(split_cache_dir(base_dir, spec) / dataset_id / f"seed_{seed}.json", bundle=bundle)
    else:
        base_dir = Path(group_splits_dir)
        base = get_or_create_split(bundle, seed, spec, base_dir)  # drawn and cached when not there yet

    plans: list[MemberPlan] = []
    for strategy in ensemble_members(cfg, ensemble):
        k = MEMBER_ORDER.index(strategy)
        splits_dir, extra = base_dir, {}
        if flags.independent_split:
            mseed = member_split_seed(seed, k)
            member = (
                make_author_split(bundle, mseed)
                if flags.author_dataset
                else redraw_stratified_validation(base, bundle, mseed, stratify=spec.stratify)
            )
            member = dataclasses.replace(member, split_seed=seed)  # the file is looked up by the base seed
            splits_dir = Path(runs_dir) / "splits" / f"{dataset_id}_s{seed}_k{k}"
            member_dir = split_cache_dir(splits_dir, spec)
            if not (member_dir / dataset_id / f"seed_{seed}.json").is_file():
                save_split(member, out_dir=member_dir)
            extra.update(independent_split=True, member_split_seed=mseed)
        init_seed = member_init_seed(seed, k) if flags.independent_init else None
        if init_seed is not None:
            extra["init_seed"] = init_seed
        plans.append(MemberPlan(strategy=strategy, splits_dir=splits_dir, init_seed=init_seed, extra_fields=extra))
    return base_dir, plans


def find_ensemble_conflicts(cfg: Mapping[str, Any], limit: int = 5) -> list[str]:
    """Completed members in `<runs_dir>/members` and completed ensembles in `<runs_dir>` made with other settings.

    Run ids do not contain the flags, the tie rule or the Standard Ensemble settings, so a change with the same
    `runs_dir` would reuse the old members / skip the old ensembles.
    """
    from ..runner import run_id_tail  # local import: runner imports this module's siblings

    runs_dir = Path(cfg.get("runs_dir", "outputs/ensemble"))
    members_dir = runs_dir / "members"
    if not members_dir.is_dir():
        return []
    flags = resolve_ensemble_flags(cfg)
    tail = run_id_tail(cfg)
    ensembles = [e for e in cfg.get("ensembles") or [] if e in ENSEMBLE_MEMBERS]
    strategies = sorted({s for e in ensembles for s in ensemble_members(cfg, e)})
    conflicts: list[str] = []
    for dataset_id in cfg.get("datasets") or []:
        for seed in cfg.get("seeds") or []:
            for strategy in strategies:
                run_path = members_dir / f"{dataset_id}_{strategy}_s{seed}{tail}"
                try:
                    if json.loads((run_path / "status.json").read_text(encoding="utf-8")).get("status") != "completed":
                        continue
                    saved = json.loads((run_path / "resolved_config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                k = MEMBER_ORDER.index(strategy)
                expected = {
                    "init_seed": member_init_seed(seed, k) if flags.independent_init else None,
                    "independent_split": True if flags.independent_split else None,
                    "author_dataset": flags.author_dataset,
                }
                got = {
                    "init_seed": saved.get("init_seed"),
                    "independent_split": saved.get("independent_split"),
                    "author_dataset": saved.get("data_revision") == AUTHOR_REVISION,
                }
                for key in expected:
                    if got[key] != expected[key]:
                        conflicts.append(f"{run_path.name}: saved {key}={got[key]!r}, config says {expected[key]!r}")
                        break
                if len(conflicts) >= limit:
                    return conflicts

    # the ensembles themselves: tie rule and, for the Standard Ensemble, its network / SVM settings
    try:
        tie_break, standard = resolve_tie_break(cfg), resolve_standard_settings(cfg)
    except ConfigError:
        return conflicts  # reported by the other checks
    for dataset_id in cfg.get("datasets") or []:
        for seed in cfg.get("seeds") or []:
            for ensemble in ensembles:
                run_path = runs_dir / f"{dataset_id}_{ensemble}_s{seed}{tail}"
                try:
                    if json.loads((run_path / "status.json").read_text(encoding="utf-8")).get("status") != "completed":
                        continue
                    saved = json.loads((run_path / "resolved_config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                expected = {"tie_break": tie_break, "standard": standard.as_record() if ensemble == "standard_nn_svm" else {}}
                got = {"tie_break": saved.get("tie_break", "prior"), "standard": saved.get("standard", {})}
                for key in expected:
                    if got[key] != expected[key]:
                        conflicts.append(f"{run_path.name}: saved {key}={got[key]!r}, config says {expected[key]!r}")
                        break
                if len(conflicts) >= limit:
                    return conflicts
    return conflicts


def validate_ensemble_config(cfg: Mapping[str, Any], release_dir: str | Path = "hf_release") -> None:
    """Check an ensemble config; raise ConfigError listing every problem (names, flags, files, stale members)."""
    from ..runner import resolve_run_suffix, validate_matrix_config  # local import: runner imports this module's siblings
    from ..tracking import ENSEMBLE_RUN_FIELDS, validate_tracking_config

    errors: list[str] = []

    ensembles = cfg.get("ensembles")
    if not isinstance(ensembles, list) or not ensembles:
        errors.append("'ensembles' must be a non-empty list.")
        ensembles = []
    for e in ensembles:
        if e not in ENSEMBLE_MEMBERS:
            errors.append(f"Unknown ensemble '{e}'. Valid: {list(ENSEMBLE_MEMBERS)}")

    flags = None
    try:
        flags = resolve_ensemble_flags(cfg)
    except ConfigError as exc:
        errors.append(str(exc))

    for resolver in (resolve_tie_break, resolve_standard_settings):
        try:
            resolver(cfg)
        except ConfigError as exc:
            errors.append(str(exc))

    try:
        validate_tracking_config(cfg.get("tracking"), ENSEMBLE_RUN_FIELDS)
    except ConfigError as exc:
        errors.append(str(exc).replace("Invalid tracking config:\n  - ", "", 1))

    # datasets / seeds / optimizer / architecture / train_order / spl are the single-model checks, applied to the
    # members; stale-run detection looks at the members directory.
    member_strategies = sorted({s for e in ensembles if e in ENSEMBLE_MEMBERS for s in ensemble_members(cfg, e)})
    matrix = {**{k: v for k, v in cfg.items() if k != "tracking"}, "strategies": member_strategies or ["no_curriculum"],
              "tracking": {"run_suffix": (cfg.get("tracking") or {}).get("run_suffix")},
              "runs_dir": str(Path(cfg.get("runs_dir", "outputs/ensemble")) / "members")}
    try:
        validate_matrix_config(matrix, release_dir=release_dir)
    except ConfigError as exc:
        errors.append(str(exc).replace("Invalid experiment config:\n  - ", "", 1))

    if flags is not None:
        if flags.author_dataset:
            for d in cfg.get("datasets") or []:
                try:
                    author_file_paths(d, cfg.get("author_data_dir"))
                except ConfigError as exc:
                    errors.append(str(exc))
        if not errors:
            stale = find_ensemble_conflicts(cfg)
            if stale:
                errors.append(
                    f"runs_dir '{cfg.get('runs_dir')}' already holds completed members made with other flags; they would "
                    "be reused as they are. Use another runs_dir (or delete those runs). Examples:\n      "
                    + "\n      ".join(stale)
                )

    if errors:
        raise ConfigError("Invalid ensemble config:\n  - " + "\n  - ".join(errors))


__all__ = [
    "AUTHOR_FILE_STEMS", "ENSEMBLE_MEMBERS", "FLAG_NAMES", "MEMBER_ORDER", "EnsembleFlags", "MemberPlan",
    "StandardSettings", "ensemble_members", "find_ensemble_conflicts", "member_init_seed", "member_split_seed",
    "plan_ensemble_members", "resolve_ensemble_flags", "resolve_standard_settings", "resolve_tie_break",
    "validate_ensemble_config",
]
