"""Basic safe mathematical primitives shared across correlation, analysis, and future feature extraction.

Follows SPEC.md:
- Safe ratio without division by zero (returns None when denominator == 0).
- Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B| with explicit empty-set handling.
"""

from __future__ import annotations

from typing import AbstractSet, Any, Optional


def safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    """Compute numerator / denominator, returning None when denominator is 0.

    Never raises ZeroDivisionError and never fakes 0.0 for undefined ratios.
    """
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def jaccard_similarity(
    set_a: AbstractSet[Any],
    set_b: AbstractSet[Any],
    empty_value: Optional[float] = None,
) -> Optional[float]:
    """Compute Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B|.

    When both sets are empty, returns `empty_value` (default: None, representing undefined/unavailable
    rather than fabricating 0.0 or 1.0 unless the caller explicitly selects a policy).
    """
    union = set_a | set_b
    if not union:
        return empty_value
    intersection = set_a & set_b
    return float(len(intersection)) / float(len(union))
