"""Unit tests for Observability-Aware Feature Extractor (BMP vs MRT strict null semantics)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.bgp.models import NormalizedBGPRecord
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.features.extractor import (
    export_feature_vectors,
    extract_features_from_correlation,
)


def _mk(
    offset_sec: float,
    source_type: str,
    record_type: str,
    prefix: str | None = "203.0.113.0/25",
    as_path: list[int] | None = None,
    next_hop: str | None = None,
    peer_state: str | None = None,
    attrs: dict | None = None,
) -> NormalizedBGPRecord:
    base = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    return NormalizedBGPRecord(
        timestamp=base + timedelta(seconds=offset_sec),
        source_type=source_type,
        source_id=f"{source_type}:r1",
        collector_id="r1",
        peer_asn=65002,
        peer_address="10.100.12.12",
        peer_state=peer_state,
        record_type=record_type,
        prefix=prefix,
        as_path=as_path,
        next_hop=next_hop,
        attributes=attrs or {},
    )


def test_observability_aware_bmp_vs_mrt_peer_state_semantics() -> None:
    # Identical route-instability pattern in BMP vs MRT (no peer_down occurred)
    bmp_recs = [
        _mk(0.0, "bmp", "announcement", "203.0.113.0/25", [65002, 65004], "10.100.12.12", attrs={"med": 100, "communities": ["65002:10"]}),
        _mk(0.5, "bmp", "withdrawal", "203.0.113.0/25"),
        _mk(1.0, "bmp", "announcement", "203.0.113.0/25", [65002, 65002, 65004], "10.100.12.99", attrs={"med": 250, "communities": ["65002:99"]}),
    ]
    mrt_recs = [
        _mk(0.0, "mrt", "announcement", "203.0.113.0/25", [65002, 65004], "10.100.12.12"),
        _mk(0.5, "mrt", "withdrawal", "203.0.113.0/25"),
        _mk(1.0, "mrt", "announcement", "203.0.113.0/25", [65002, 65002, 65004], "10.100.12.99"),
    ]

    cfg = CorrelatorConfig(
        window_type="idle_time",
        window_size_seconds=None,
        idle_timeout_seconds=2.0,
        grouping_key="peer",
        include_peer_state_records=True,
        retain_member_records=True,
    )

    bmp_vec = extract_features_from_correlation(EventCorrelator(cfg).correlate(bmp_recs))[0]
    mrt_vec = extract_features_from_correlation(EventCorrelator(cfg).correlate(mrt_recs))[0]

    # BMP: peer_state IS observable -> 0 is a genuine observed zero
    assert bmp_vec.avail_peer_state is True
    assert bmp_vec.peer_state_change_count == 0
    assert bmp_vec.peer_down_count == 0
    assert bmp_vec.peer_up_count == 0

    # MRT: peer_state is NOT observable -> MUST be None, NEVER 0!
    assert mrt_vec.avail_peer_state is False
    assert mrt_vec.peer_state_change_count is None
    assert mrt_vec.peer_down_count is None
    assert mrt_vec.peer_up_count is None

    # Shared structural features match
    assert bmp_vec.update_count == 3
    assert bmp_vec.announcement_count == 2
    assert bmp_vec.withdrawal_count == 1
    assert bmp_vec.withdrawal_announcement_ratio == pytest.approx(0.5)
    assert bmp_vec.unique_prefix_count == 1
    assert bmp_vec.updates_per_prefix == pytest.approx(3.0)
    assert bmp_vec.prefix_recurrence == pytest.approx(1.0)
    assert bmp_vec.prefix_overlap_ann_wd == pytest.approx(1.0)
    assert bmp_vec.as_path_change_count == 1
    assert bmp_vec.next_hop_change_count == 1
    assert bmp_vec.med_change_count == 1
    assert bmp_vec.community_change_count == 1
    assert bmp_vec.avail_med is True
    assert mrt_vec.avail_med is False
    assert mrt_vec.med_change_count is None


def test_withdrawal_only_window_sets_unobserved_path_features_to_none(tmp_path) -> None:
    recs = [
        _mk(0.0, "bmp", "state", prefix=None, peer_state="down"),
        _mk(0.2, "bmp", "withdrawal", prefix="192.0.2.0/25"),
        _mk(0.4, "bmp", "withdrawal", prefix="192.0.2.128/25"),
        # Second window after 5s gap to test prev_window_overlap
        _mk(6.0, "bmp", "announcement", prefix="192.0.2.0/25", as_path=[65002, 65004], next_hop="10.100.12.12"),
    ]
    cfg = CorrelatorConfig(
        window_type="idle_time",
        window_size_seconds=None,
        idle_timeout_seconds=2.0,
        grouping_key="peer",
        include_peer_state_records=True,
        retain_member_records=True,
    )
    vecs = extract_features_from_correlation(EventCorrelator(cfg).correlate(recs))
    assert len(vecs) == 2

    v0, v1 = vecs
    # Window 0: pure peer_down + withdrawals
    assert v0.peer_down_count == 1
    assert v0.withdrawal_announcement_ratio is None  # 0 announcements -> None (no ZeroDivision)
    assert v0.avail_as_path is False
    assert v0.as_path_change_count is None
    assert v0.avail_next_hop is False
    assert v0.next_hop_change_count is None
    assert v0.prefix_overlap_prev_window is None
    assert v0.avail_prev_window_overlap is False

    # Window 1: overlaps 1 of 2 prefixes from Window 0 -> Jaccard = 1/2 = 0.5
    assert v1.avail_prev_window_overlap is True
    assert v1.prefix_overlap_prev_window == pytest.approx(0.5)
    assert v1.avail_as_path is True
    assert v1.as_path_change_count == 0

    # Export Parquet & JSONL cleanly
    out = export_feature_vectors(vecs, tmp_path / "feats", stem="test_feats", fmt="both")
    assert out["jsonl"].exists()
    assert out["parquet"].exists()
