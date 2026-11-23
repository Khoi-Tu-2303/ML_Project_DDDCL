"""Ensembles of the six member networks (and the SVM paper baseline).

voting.py   hard voting with the tie-break rule, the two ensemble evaluations, diversity and cost accounting
config.py   ensemble settings: members, protocol flags, voting / Standard Ensemble options, validation, member planning

Everything public is re-exported here, so `from dddcl.ensemble import hard_voting_with_tie_break` and
`from dddcl.ensemble import plan_ensemble_members` both work.
"""

from .config import (
    ENSEMBLE_MEMBERS,
    FLAG_NAMES,
    MEMBER_ORDER,
    SVM_KERNELS,
    SVM_SCALERS,
    SVM_TEST_SCALING,
    SVM_TRAIN_ROWS,
    EnsembleFlags,
    MemberPlan,
    StandardSettings,
    ensemble_members,
    find_ensemble_conflicts,
    member_init_seed,
    member_split_seed,
    plan_ensemble_members,
    resolve_ensemble_flags,
    resolve_standard_settings,
    resolve_tie_break,
    validate_ensemble_config,
)
from .voting import (
    DEFAULT_SVM_PARAMS,
    TIE_BREAKS,
    EnsembleResult,
    MemberPrediction,
    align_member_predictions,
    compute_pairwise_disagreement,
    evaluate_ddcl_6strategy_ensemble,
    evaluate_standard_paper_baseline,
    hard_voting_with_tie_break,
    load_predictions_csv,
    prepare_svm_inputs,
    save_ensemble_result,
)

__all__ = [
    # voting
    "DEFAULT_SVM_PARAMS",
    "TIE_BREAKS",
    "EnsembleResult",
    "MemberPrediction",
    "align_member_predictions",
    "compute_pairwise_disagreement",
    "evaluate_ddcl_6strategy_ensemble",
    "evaluate_standard_paper_baseline",
    "hard_voting_with_tie_break",
    "load_predictions_csv",
    "prepare_svm_inputs",
    "save_ensemble_result",
    # config
    "ENSEMBLE_MEMBERS",
    "FLAG_NAMES",
    "MEMBER_ORDER",
    "SVM_KERNELS",
    "SVM_SCALERS",
    "SVM_TEST_SCALING",
    "SVM_TRAIN_ROWS",
    "EnsembleFlags",
    "MemberPlan",
    "StandardSettings",
    "ensemble_members",
    "find_ensemble_conflicts",
    "member_init_seed",
    "member_split_seed",
    "plan_ensemble_members",
    "resolve_ensemble_flags",
    "resolve_standard_settings",
    "resolve_tie_break",
    "validate_ensemble_config",
]
