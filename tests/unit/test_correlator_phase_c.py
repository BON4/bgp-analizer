"""Unit tests for Phase C EventCorrelator: idle_time, hybrid, peer_state, and aggregation_wait."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.bgp.models import NormalizedBGPRecord
from src.correlation.correlator import CorrelatorConfig, EventCorrelator


def _rec(
    offset_sec: float,
    record_type: str = "announcement",
    source_type: str = "bmp",
    peer_address: str = "10.100.12.12",
    peer_asn: int = 65002,
    prefix: str | None = "203.0.113.0/24",
    peer_state: str | None = None,
) -> NormalizedBGPRecord:
    base = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    return NormalizedBGPRecord(
        timestamp=base + timedelta(seconds=offset_sec),
        source_type=source_type,
        source_id=f"{source_type}:r1",
        collector_id="r1",
        peer_asn=peer_asn,
        peer_address=peer_address,
        peer_state=peer_state,
        record_type=record_type,
        prefix=prefix,
        as_path=[65002, 65004] if record_type == "announcement" else None,
        next_hop=peer_address if record_type == "announcement" else None,
    )


def test_idle_time_window_splits_on_gap_and_is_deterministic() -> None:
    # Burst 1: t=0, 0.5, 1.2 (all gaps <= 2.0s)
    # Gap of 3.8s (> 2.0s) -> closes Burst 1 at t=1.2 + 2.0 = 3.2 (agg_wait=3.2s)
    # Burst 2: t=5.0, 5.5 -> closes at stream_eof (t=5.5 + 2.0 = 7.5, agg_wait=2.5s)
    ordered = [
        _rec(0.0, "state", prefix=None, peer_state="down"),
        _rec(0.5, "withdrawal", prefix="203.0.113.0/25"),
        _rec(1.2, "withdrawal", prefix="203.0.113.128/25"),
        _rec(5.0, "state", prefix=None, peer_state="up"),
        _rec(5.5, "announcement", prefix="203.0.113.0/25"),
    ]
    shuffled = [ordered[4], ordered[1], ordered[3], ordered[0], ordered[2]]

    cfg = CorrelatorConfig(
        window_type="idle_time",
        window_size_seconds=None,
        idle_timeout_seconds=2.0,
        grouping_key="peer",
        include_peer_state_records=True,
        retain_member_records=True,
    )
    res1 = EventCorrelator(cfg).correlate(ordered)
    res2 = EventCorrelator(cfg).correlate(shuffled)

    assert res1.events == res2.events
    assert len(res1.events) == 2

    ev0, ev1 = res1.events
    assert ev0.open_reason == "first_record_arrival"
    assert ev0.close_reason == "idle_timeout"
    assert ev0.peer_down_count == 1
    assert ev0.peer_up_count == 0
    assert ev0.withdrawal_count == 2
    assert ev0.aggregation_wait_seconds == pytest.approx(3.2)
    assert len(res1.event_records[ev0.event_id]) == 3

    assert ev1.open_reason == "after_idle_timeout"
    assert ev1.close_reason == "stream_eof"
    assert ev1.peer_up_count == 1
    assert ev1.announcement_count == 1
    assert ev1.aggregation_wait_seconds == pytest.approx(2.5)


def test_hybrid_window_caps_long_continuous_storm() -> None:
    # Continuous updates every 1.0s for 12s (gap always <= 2.0s)
    # With hybrid(tau_idle=2.0s, max_duration=5.0s):
    #   Window 1: t=0,1,2,3,4 -> t=5 triggers max_window_duration (elapsed=5.0 >= 5.0)
    #   Window 2: t=5,6,7,8,9 -> t=10 triggers max_window_duration
    #   Window 3: t=10,11 -> closes at stream_eof
    records = [_rec(float(t), "announcement", prefix=f"203.0.113.{t}/32") for t in range(12)]
    cfg = CorrelatorConfig(
        window_type="hybrid",
        window_size_seconds=5.0,
        idle_timeout_seconds=2.0,
        grouping_key="peer",
        retain_member_records=True,
    )
    res = EventCorrelator(cfg).correlate(records)
    assert len(res.events) == 3
    assert [e.update_count for e in res.events] == [5, 5, 2]
    assert [e.close_reason for e in res.events] == [
        "max_window_duration",
        "max_window_duration",
        "stream_eof",
    ]
    assert res.events[0].aggregation_wait_seconds == pytest.approx(5.0)
    assert res.events[1].aggregation_wait_seconds == pytest.approx(5.0)
    assert res.events[2].aggregation_wait_seconds == pytest.approx(3.0)


def test_phase_c_config_validation() -> None:
    with pytest.raises(ValueError, match="idle_timeout_seconds"):
        CorrelatorConfig(window_type="idle_time", idle_timeout_seconds=None)
    with pytest.raises(ValueError, match="window_size_seconds"):
        CorrelatorConfig(window_type="hybrid", window_size_seconds=None, idle_timeout_seconds=2.0)
    with pytest.raises(ValueError, match="idle_timeout_seconds"):
        CorrelatorConfig(window_type="hybrid", window_size_seconds=10.0, idle_timeout_seconds=0.0)
