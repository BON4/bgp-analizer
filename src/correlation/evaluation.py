"""Correlation segmentation and latency evaluation (Experiment E2).

Evaluates EventCorrelator windows against an independent Ground Truth journal
(FRR/BMP contour) and computes honest decomposed latency percentiles (p50/p95/p99):
- segmentation quality: incident recall, missed incidents, fragmentation, false merges
- latency breakdown (ADR-005):
  * aggregation_wait_seconds (first record to window close)
  * feature_extraction_latency_ms
  * end_to_end_correlation_latency_seconds (Ground Truth injection_start_utc to
    first matched window close + feature extraction)
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

from src.bgp.models import CorrelatedEvent, parse_utc_iso
from src.features.basic import safe_ratio
from src.ingestion.ground_truth import GroundTruthEntry

if TYPE_CHECKING:
    from src.features.extractor import EventFeatureVector


def compute_percentiles(values: Sequence[float]) -> dict[str, Optional[float]]:
    """Compute count/min/mean/p50/p95/p99/max without fabricating 0 for empty sequences."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p50": round(float(np.percentile(arr, 50)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "p99": round(float(np.percentile(arr, 99)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def evaluate_correlation_against_ground_truth(
    events: Sequence[CorrelatedEvent],
    ground_truth: Sequence[GroundTruthEntry],
    feature_vectors: Optional[Sequence[EventFeatureVector]] = None,
    match_tolerance_after_sec: float = 1.0,
) -> dict[str, Any]:
    """Evaluate segmentation quality and decomposed latency against Ground Truth incidents.

    An event matches a Ground Truth incident when the event's active record span
    `[first_record_utc, last_record_utc]` overlaps `[injection_start_utc, injection_end_utc + tol]`.
    """
    feat_latency_by_id: dict[str, float] = {}
    if feature_vectors is not None:
        for fv in feature_vectors:
            feat_latency_by_id[fv.event_id] = fv.feature_extraction_latency_ms

    gt_bounds = [
        (
            entry,
            parse_utc_iso(entry.injection_start_utc),
            parse_utc_iso(entry.injection_end_utc) + timedelta(seconds=match_tolerance_after_sec),
        )
        for entry in ground_truth
    ]

    incident_to_events: dict[str, list[CorrelatedEvent]] = defaultdict(list)
    event_to_incidents: dict[str, list[str]] = defaultdict(list)

    for ev in events:
        ev_start = ev.first_record_utc
        ev_end = ev.last_record_utc
        for entry, gt_start, gt_end in gt_bounds:
            # Interval overlap check: [ev_start, ev_end] ∩ [gt_start, gt_end] != ∅
            if ev_start <= gt_end and ev_end >= gt_start:
                incident_to_events[entry.incident_id].append(ev)
                event_to_incidents[ev.event_id].append(entry.incident_id)

    total_incidents = len(ground_truth)
    matched_incidents = 0
    missed_incidents = 0
    fragmented_incidents = 0
    windows_per_matched: list[int] = []
    e2e_latencies_sec: list[float] = []
    per_incident_details: list[dict[str, Any]] = []

    for entry, gt_start, _ in gt_bounds:
        matched = sorted(
            incident_to_events.get(entry.incident_id, []),
            key=lambda e: (e.window_end_utc, e.event_id),
        )
        n_win = len(matched)
        if n_win == 0:
            missed_incidents += 1
            e2e_sec: Optional[float] = None
        else:
            matched_incidents += 1
            windows_per_matched.append(n_win)
            if n_win > 1:
                fragmented_incidents += 1
            earliest_closed = matched[0]
            feat_sec = feat_latency_by_id.get(earliest_closed.event_id, 0.0) / 1000.0
            e2e_sec = max(
                0.0,
                (earliest_closed.window_end_utc - gt_start).total_seconds() + feat_sec,
            )
            e2e_latencies_sec.append(e2e_sec)

        per_incident_details.append(
            {
                "incident_id": entry.incident_id,
                "label_class": entry.label_class,
                "matched_window_count": n_win,
                "fragmented": n_win > 1,
                "missed": n_win == 0,
                "end_to_end_correlation_latency_seconds": round(e2e_sec, 6)
                if e2e_sec is not None
                else None,
            }
        )

    false_merge_events = [
        ev_id for ev_id, inc_ids in event_to_incidents.items() if len(set(inc_ids)) >= 2
    ]
    unmatched_events = [ev.event_id for ev in events if ev.event_id not in event_to_incidents]

    agg_waits = [ev.aggregation_wait_seconds for ev in events]
    feat_latencies_ms = [fv.feature_extraction_latency_ms for fv in feature_vectors] if feature_vectors else []

    return {
        "segmentation": {
            "total_incidents": total_incidents,
            "matched_incidents": matched_incidents,
            "missed_incidents": missed_incidents,
            "incident_recall": safe_ratio(matched_incidents, total_incidents),
            "fragmented_incidents": fragmented_incidents,
            "fragmentation_rate": safe_ratio(fragmented_incidents, matched_incidents),
            "mean_windows_per_matched_incident": safe_ratio(
                sum(windows_per_matched), len(windows_per_matched)
            ),
            "max_windows_per_incident": max(windows_per_matched) if windows_per_matched else None,
            "total_windows": len(events),
            "false_merge_windows": len(false_merge_events),
            "false_merge_rate": safe_ratio(len(false_merge_events), len(events)),
            "unmatched_windows": len(unmatched_events),
        },
        "latency": {
            "aggregation_wait_seconds": compute_percentiles(agg_waits),
            "feature_extraction_latency_ms": compute_percentiles(feat_latencies_ms),
            "end_to_end_correlation_latency_seconds": compute_percentiles(e2e_latencies_sec),
        },
        "per_incident": per_incident_details,
    }
