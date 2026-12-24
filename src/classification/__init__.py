"""Classification, post-hoc calibration, and Observability-Aware TreeSHAP XAI (Phase D)."""

from src.classification.calibration import (
    TemperatureScaler,
    UnknownThresholdResult,
    apply_unknown_threshold,
    expected_calibration_error,
    multiclass_brier_score,
    tune_unknown_threshold,
)
from src.classification.dataset import (
    KNOWN_CLASSES,
    MODEL_FEATURE_COLUMNS,
    GroupSplitResult,
    align_features_with_ground_truth,
    build_leave_one_run_out_splits,
    extract_X_y,
    extract_availability_df,
    group_aware_train_val_test_split,
)
from src.classification.models import (
    GBDTModel,
    RandomForestBaseline,
    StructuralRuleBaseline,
    ThresholdBaseline,
)
from src.classification.xai import (
    IncidentCard,
    ObservabilityAwareTreeSHAP,
    SHAPFactor,
    audit_mrt_observability_soundness,
    evaluate_faithfulness,
    evaluate_stability,
)

__all__ = [
    "GBDTModel",
    "GroupSplitResult",
    "IncidentCard",
    "KNOWN_CLASSES",
    "MODEL_FEATURE_COLUMNS",
    "ObservabilityAwareTreeSHAP",
    "RandomForestBaseline",
    "SHAPFactor",
    "StructuralRuleBaseline",
    "TemperatureScaler",
    "ThresholdBaseline",
    "UnknownThresholdResult",
    "align_features_with_ground_truth",
    "apply_unknown_threshold",
    "audit_mrt_observability_soundness",
    "build_leave_one_run_out_splits",
    "evaluate_faithfulness",
    "evaluate_stability",
    "expected_calibration_error",
    "extract_X_y",
    "extract_availability_df",
    "group_aware_train_val_test_split",
    "multiclass_brier_score",
    "tune_unknown_threshold",
]
