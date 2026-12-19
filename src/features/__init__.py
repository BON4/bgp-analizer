"""Feature engineering primitives and Observability-Aware Feature Extractor (Phase C)."""

from src.features.basic import jaccard_similarity, safe_ratio
from src.features.extractor import (
    AVAILABILITY_MASK_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    EventFeatureVector,
    FeatureExtractionConfig,
    export_feature_vectors,
    extract_event_features,
    extract_features_from_correlation,
    feature_vectors_to_dataframe,
)

__all__ = [
    "AVAILABILITY_MASK_COLUMNS",
    "EventFeatureVector",
    "FeatureExtractionConfig",
    "NUMERIC_FEATURE_COLUMNS",
    "export_feature_vectors",
    "extract_event_features",
    "extract_features_from_correlation",
    "feature_vectors_to_dataframe",
    "jaccard_similarity",
    "safe_ratio",
]
