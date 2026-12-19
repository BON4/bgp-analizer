"""Unit tests for Stage 1 EventCorrelator (fixed & sliding windows, peer grouping, determinism)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.bgp.models import NormalizedBGPRecord
from src.correlation.correlator import CorrelatorConfig, EventCorrelator


def _make_rec(
    offset_sec: float,
    record_type: str = "announcement",
    peer_address: str | None = "192.0.2.1",
    peer_asn: int | None = 64500,
    prefix: str | None = "203.0.113.0/24",
    collector_id: str | None = "rrc00",
) -> NormalizedBGPRecord:
    base = datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc)
    return NormalizedBGPRecord(
        timestamp=base + timedelta(seconds=offset_sec),
        source_type="mrt",
        source_id="ris:rrc00:synthetic",
        collector_id=collector_id,
        peer_asn=peer_asn,
        peer_address=peer_address,
        peer_state=None,
        record_type=record_type,
        prefix=prefix,
        as_path=[64500, 64510] if record_type == "announcement" else None,
        next_hop=peer_address if record_type == "announcement" else None,
    )


def test_fixed_window_grouped_by_peer() -> None:
    records = [
        _make_rec(1.0, "announcement", "192.0.2.1", 64500, "203.0.113.0/24"),
        _make_rec(4.0, "withdrawal", "192.0.2.1", 64500, "203.0.113.0/24"),
        _make_rec(9.0, "announcement", "192.0.2.1", 64500, "198.51.100.0/24"),
        # Second peer in same [0, 10) window
        _make_rec(5.0, "withdrawal", "192.0.2.2", 64501, "198.51.100.0/24"),
        # Exact boundary t=10.0 belongs to next window [10, 20)
        _make_rec(10.0, "announcement", "192.0.2.1", 64500, "203.0.113.0/24"),
    ]

    corr = EventCorrelator(
        CorrelatorConfig(window_type="fixed", window_size_seconds=10.0, grouping_key="peer")
    )
    res = corr.correlate(records)

    assert res.stats.input_records == 5
    assert res.stats.groups_observed == 2
    assert res.stats.windows_emitted == 3

    # First two events are window [0, 10) for peer1 and peer2
    ev_p1_w0 = res.events[0]
    ev_p2_w0 = res.events[1]
    ev_p1_w1 = res.events[2]

    assert ev_p1_w0.group_value == "peer:192.0.2.1|asn:64500"
    assert ev_p1_w0.update_count == 3
    assert ev_p1_w0.announcement_count == 2
    assert ev_p1_w0.withdrawal_count == 1
    assert ev_p1_w0.unique_prefix_count == 2
    assert ev_p1_w0.withdrawal_announcement_ratio == pytest.approx(0.5)
    assert ev_p1_w0.open_reason == "fixed_window_start"
    assert ev_p1_w0.close_reason == "fixed_window_end"

    # Peer 2 had 1 withdrawal and 0 announcements -> ratio MUST be None (not 0 or inf)
    assert ev_p2_w0.group_value == "peer:192.0.2.2|asn:64501"
    assert ev_p2_w0.withdrawal_count == 1
    assert ev_p2_w0.announcement_count == 0
    assert ev_p2_w0.withdrawal_announcement_ratio is None

    # t=10.0 is in [10, 20)
    assert ev_p1_w1.window_start_utc == datetime(2024, 1, 15, 0, 0, 10, tzinfo=timezone.utc)
    assert ev_p1_w1.window_end_utc == datetime(2024, 1, 15, 0, 0, 20, tzinfo=timezone.utc)
    assert ev_p1_w1.update_count == 1


def test_sliding_window_overlap_and_counts() -> None:
    # Window size 10s, step 5s.
    # Record at t=6.0 belongs to [0, 10) and [5, 15).
    # Record at t=11.0 belongs to [5, 15) and [10, 20).
    records = [
        _make_rec(6.0, "announcement", "192.0.2.1", 64500, "203.0.113.0/24"),
        _make_rec(11.0, "withdrawal", "192.0.2.1", 64500, "198.51.100.0/24"),
    ]
    corr = EventCorrelator(
        CorrelatorConfig(
            window_type="sliding",
            window_size_seconds=10.0,
            step_seconds=5.0,
            grouping_key="peer",
        )
    )
    res = corr.correlate(records)
    assert len(res.events) == 3

    starts = [int(ev.window_start_utc.second) for ev in res.events]
    counts = [ev.update_count for ev in res.events]
    assert starts == [0, 5, 10]
    assert counts == [1, 2, 1]
    assert res.events[1].unique_prefix_count == 2
    assert res.events[1].announcement_count == 1
    assert res.events[1].withdrawal_count == 1


def test_out_of_order_determinism_and_missing_peer() -> None:
    ordered = [
        _make_rec(1.0, "announcement", None, None, "203.0.113.0/24"),
        _make_rec(3.0, "withdrawal", None, None, None),
        _make_rec(12.0, "announcement", "192.0.2.5", 64505, "198.51.100.0/24"),
    ]
    shuffled = [ordered[2], ordered[0], ordered[1]]

    cfg = CorrelatorConfig(window_type="fixed", window_size_seconds=10.0, grouping_key="peer")
    res_ordered = EventCorrelator(cfg).correlate(ordered)
    res_shuffled = EventCorrelator(cfg).correlate(shuffled)

    assert res_ordered.events == res_shuffled.events
    assert res_ordered.stats.out_of_order_records == 0
    assert res_shuffled.stats.out_of_order_records == 2

    # Missing peer explicitly grouped as peer:unknown (not 0)
    assert res_ordered.events[0].group_value == "peer:unknown"
    assert res_ordered.events[0].data_quality["missing_prefix_count"] == 1
    assert res_ordered.events[0].data_quality["missing_peer_state_count"] == 2


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported window_type"):
        CorrelatorConfig(window_type="invalid")
    with pytest.raises(ValueError, match="step_seconds"):
        CorrelatorConfig(window_type="sliding", window_size_seconds=5.0, step_seconds=10.0)
    with pytest.raises(ValueError, match="grouping_key"):
        CorrelatorConfig(grouping_key="asn_only")


def test_grouping_keys_and_spec_delta_t_candidates() -> None:
    records = [
        _make_rec(1.0, "announcement", "192.0.2.1", 64500, "203.0.113.0/24", collector_id="rrc00"),
        _make_rec(2.0, "withdrawal", "192.0.2.2", 64501, "198.51.100.0/24", collector_id="rrc00"),
        _make_rec(3.0, "announcement", "192.0.2.3", 64502, "192.0.2.0/24", collector_id="rrc01"),
    ]

    # global groups all 3 into 1 window for delta_t = 5s
    g_res = EventCorrelator(
        CorrelatorConfig(window_type="fixed", window_size_seconds=5.0, grouping_key="global")
    ).correlate(records)
    assert len(g_res.events) == 1
    assert g_res.events[0].group_value == "global"
    assert g_res.events[0].update_count == 3
    assert g_res.events[0].unique_peer_count == 3

    # collector groups into rrc00 (2) and rrc01 (1)
    c_res = EventCorrelator(
        CorrelatorConfig(window_type="fixed", window_size_seconds=5.0, grouping_key="collector")
    ).correlate(records)
    assert len(c_res.events) == 2
    assert [e.group_value for e in c_res.events] == ["collector:rrc00", "collector:rrc01"]

    # combined groups by collector|peer (3 groups)
    comb_res = EventCorrelator(
        CorrelatorConfig(window_type="fixed", window_size_seconds=5.0, grouping_key="combined")
    ).correlate(records)
    assert len(comb_res.events) == 3

    # Verify all SPEC.md candidate delta_t values (1, 5, 10, 30) run deterministically
    for dt in (1.0, 5.0, 10.0, 30.0):
        res = EventCorrelator(
            CorrelatorConfig(window_type="fixed", window_size_seconds=dt, grouping_key="global")
        ).correlate(records)
        assert sum(e.update_count for e in res.events) == 3


def test_correlator_empty_input() -> None:
    res = EventCorrelator(CorrelatorConfig()).correlate([])
    assert res.events == []
    assert res.stats.input_records == 0
    assert res.stats.windows_emitted == 0
