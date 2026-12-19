"""Unit tests for Experiment E2 segmentation and latency evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.bgp.models import NormalizedBGPRecord
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.correlation.evaluation import evaluate_correlation_against_ground_truth
from src.features.extractor import extract_features_from_correlation
from src.ingestion.ground_truth import GroundTruthEntry


def _gt(inc_id: str, label: str, start_s: float, end_s: float) -> GroundTruthEntry:
    base = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    return GroundTruthEntry.create(
        run_id="r",
        scenario_id=inc_id,
        incident_id=inc_id,
        label_class=label,
        seed=42,
        injection_start_utc=base + timedelta(seconds=start_s),
        injection_end_utc=base + timedelta(seconds=end_s),
        topology_version="topo_v1",
        topology_graph_path="testbed/topology_graph.json",
        affected_peers=["10.100.12.12"],
        affected_prefixes=["203.0.113.0/25"],
    )


def _rec(offset_s: float) -> NormalizedBGPRecord:
    base = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    return NormalizedBGPRecord(
        timestamp=base + timedelta(seconds=offset_s),
        source_type="bmp",
        source_id="frr_bmp:r1",
        collector_id="r1",
        peer_asn=65002,
        peer_address="10.100.12.12",
        record_type="announcement",
        prefix="203.0.113.0/25",
        as_path=[65002, 65004],
        next_hop="10.100.12.12",
    )


def test_e2_detects_clean_match_fragmentation_missed_and_false_merge() -> None:
    gt = [
        _gt("inc1", "PEER_FAILURE", 0.0, 3.0),
        _gt("inc2", "ROUTE_INSTABILITY", 10.0, 14.0),
        _gt("inc3", "POLICY_CHANGE", 30.0, 33.0),  # missed: no records around t=30..33
    ]
    recs = [
        _rec(0.5),
        _rec(1.0),  # inside inc1
        _rec(10.5),
        _rec(13.5),  # inside inc2
    ]

    # Case 1: idle_time(2.0s) cleanly segments inc1 (1 window), fragments inc2 (gap 3.0s > 2.0s -> 2 windows), misses inc3
    cfg_idle = CorrelatorConfig(
        window_type="idle_time",
        window_size_seconds=None,
        idle_timeout_seconds=2.0,
        grouping_key="global",
        retain_member_records=True,
    )
    res_idle = EventCorrelator(cfg_idle).correlate(recs)
    vecs_idle = extract_features_from_correlation(res_idle)
    ev_idle = evaluate_correlation_against_ground_truth(res_idle.events, gt, vecs_idle)

    assert ev_idle["segmentation"]["matched_incidents"] == 2
    assert ev_idle["segmentation"]["missed_incidents"] == 1
    assert ev_idle["segmentation"]["fragmented_incidents"] == 1
    assert ev_idle["segmentation"]["false_merge_windows"] == 0
    assert ev_idle["latency"]["end_to_end_correlation_latency_seconds"]["p50"] is not None

    # Case 2: fixed 30s merges inc1 and inc2 into ONE window -> false_merge_windows == 1!
    cfg_big = CorrelatorConfig(
        window_type="fixed",
        window_size_seconds=30.0,
        grouping_key="global",
        retain_member_records=True,
    )
    res_big = EventCorrelator(cfg_big).correlate(recs)
    ev_big = evaluate_correlation_against_ground_truth(res_big.events, gt)
    assert ev_big["segmentation"]["false_merge_windows"] == 1
    assert ev_big["segmentation"]["false_merge_rate"] == pytest.approx(1.0)
