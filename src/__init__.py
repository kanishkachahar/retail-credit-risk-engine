"""Core modules for the Retail Credit Risk & Underwriting Decision Engine."""

import warnings

try:
    from tqdm import TqdmWarning

    warnings.filterwarnings("ignore", category=TqdmWarning)
except ImportError:
    pass

from src.config import load_config, get_project_root, resolve_path
from src.binning import WOEBinner
from src.scorecard import CreditScorecard
from src.evaluation import (
    ks_statistic,
    gini_coefficient,
    ece_score,
    evaluate_binary_model,
    bootstrap_metric_ci,
    decile_table,
)
from src.expected_loss import (
    ExpectedLossEngine,
    validate_application_scope,
    apply_scope_override,
)
from src.monitoring import calculate_psi, compute_csi, psi_status
from src.explainability import (
    AdverseActionExplainer,
    XGBoostReasonCodeExplainer,
    build_decision_reasons,
)

__all__ = [
    "load_config",
    "get_project_root",
    "resolve_path",
    "WOEBinner",
    "CreditScorecard",
    "ks_statistic",
    "gini_coefficient",
    "ece_score",
    "evaluate_binary_model",
    "bootstrap_metric_ci",
    "decile_table",
    "ExpectedLossEngine",
    "calculate_psi",
    "compute_csi",
    "psi_status",
    "AdverseActionExplainer",
    "XGBoostReasonCodeExplainer",
    "build_decision_reasons",
]
