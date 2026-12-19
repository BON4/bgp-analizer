"""Normalization adapters from source-specific formats (MRT and BMP) to NormalizedBGPRecord."""

from src.normalization.bmp_adapter import (
    BMPNormalizationStats,
    normalize_bmp_event,
    normalize_bmp_stream,
    read_decoded_bmp_jsonl,
)
from src.normalization.mrt_adapter import (
    MRTNormalizationStats,
    normalize_mrt_elem,
    normalize_mrt_stream,
)

__all__ = [
    "BMPNormalizationStats",
    "MRTNormalizationStats",
    "normalize_bmp_event",
    "normalize_bmp_stream",
    "normalize_mrt_elem",
    "normalize_mrt_stream",
    "read_decoded_bmp_jsonl",
]
