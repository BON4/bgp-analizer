"""Unit tests for BMP -> NormalizedBGPRecord adapter and independent Ground Truth journal."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.bgp.io import read_parquet, write_parquet
from src.ingestion.ground_truth import GroundTruthEntry, GroundTruthJournal
from src.normalization.bmp_adapter import (
    BMPNormalizationStats,
    normalize_bmp_stream,
)


def test_bmp_adapter_preserves_peer_state_and_policy_view_filter(tmp_path: Path) -> None:
    events = [
        {
            "timestamp_utc": "2026-12-19T12:00:00.000000Z",
            "timestamp_source": "collector_receive_utc",
            "received_at_utc": "2026-12-19T12:00:00.000000Z",
            "router_address": "10.100.0.11",
            "router_name": "r1",
            "bmp_message_type": "initiation",
            "event_kind": "initiation",
        },
        {
            "timestamp_utc": "2026-12-19T12:00:01.000000Z",
            "timestamp_source": "bmp_header_utc",
            "received_at_utc": "2026-12-19T12:00:01.010000Z",
            "router_address": "10.100.0.11",
            "router_name": "r1",
            "bmp_message_type": "peer_up",
            "event_kind": "peer_up",
            "peer_asn": 65002,
            "peer_address": "10.100.12.2",
            "peer_state": "up",
            "post_policy": False,
        },
        {
            "timestamp_utc": "2026-12-19T12:00:02.000000Z",
            "timestamp_source": "bmp_header_utc",
            "received_at_utc": "2026-12-19T12:00:02.010000Z",
            "router_address": "10.100.0.11",
            "router_name": "r1",
            "bmp_message_type": "route_monitoring",
            "event_kind": "announcement",
            "peer_asn": 65002,
            "peer_address": "10.100.12.2",
            "post_policy": False,
            "prefix": "203.0.113.0/25",
            "as_path": [65002, 65004],
            "next_hop": "10.100.12.2",
            "med": 100,
        },
        # Duplicate post-policy copy should be filtered when policy_view="pre_policy"
        {
            "timestamp_utc": "2026-12-19T12:00:02.000000Z",
            "timestamp_source": "bmp_header_utc",
            "received_at_utc": "2026-12-19T12:00:02.015000Z",
            "router_address": "10.100.0.11",
            "router_name": "r1",
            "bmp_message_type": "route_monitoring",
            "event_kind": "announcement",
            "peer_asn": 65002,
            "peer_address": "10.100.12.2",
            "post_policy": True,
            "prefix": "203.0.113.0/25",
            "as_path": [65002, 65004],
            "next_hop": "10.100.12.2",
        },
        {
            "timestamp_utc": "2026-12-19T12:00:05.000000Z",
            "timestamp_source": "bmp_header_utc",
            "received_at_utc": "2026-12-19T12:00:05.005000Z",
            "router_address": "10.100.0.11",
            "router_name": "r1",
            "bmp_message_type": "peer_down",
            "event_kind": "peer_down",
            "peer_asn": 65002,
            "peer_address": "10.100.12.2",
            "peer_state": "down",
            "peer_down_reason": 1,
            "bgp_error_code": 6,
            "bgp_error_subcode": 2,
        },
    ]

    stats = BMPNormalizationStats()
    records = normalize_bmp_stream(events, policy_view="pre_policy", stats=stats)

    assert stats.input_events == 5
    assert stats.skipped_control_events == 1
    assert stats.skipped_policy_view_events == 1
    assert stats.output_records == 3
    assert stats.peer_up_records == 1
    assert stats.peer_down_records == 1
    assert stats.announcements == 1

    assert all(r.source_type == "bmp" for r in records)
    assert records[0].record_type == "state"
    assert records[0].peer_state == "up"
    assert "peer_state" in records[0].observed_fields
    assert records[1].record_type == "announcement"
    assert records[1].peer_state is None
    assert records[2].record_type == "state"
    assert records[2].peer_state == "down"
    assert records[2].attributes["peer_down_reason"] == 1
    assert records[2].attributes["bgp_error_code"] == 6

    # Parquet roundtrip preserves all BMP fields and nulls
    pq_path = tmp_path / "bmp.parquet"
    write_parquet(records, pq_path)
    assert read_parquet(pq_path) == records


def test_ground_truth_journal_and_epicenter_fields(tmp_path: Path) -> None:
    journal = GroundTruthJournal(tmp_path / "ground_truth.jsonl")
    t0 = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=5)

    entry = GroundTruthEntry.create(
        run_id="run_001",
        scenario_id="peer_failure_seed42",
        incident_id="run_001_peer_failure_seed42",
        label_class="PEER_FAILURE",
        seed=42,
        injection_start_utc=t0,
        injection_end_utc=t1,
        topology_version="topo_4node_diamond_v1",
        topology_graph_path="testbed/topology_graph.json",
        affected_peers=["10.100.12.2"],
        affected_prefixes=["203.0.113.0/25", "192.0.2.0/25"],
        root_cause_node_id="r2",
        root_cause_edge_id="r1-r2",
    )
    journal.append(entry)

    loaded = journal.read_all()
    assert len(loaded) == 1
    assert loaded[0] == entry
    assert loaded[0].root_cause_node_id == "r2"
    assert loaded[0].root_cause_edge_id == "r1-r2"

    with pytest.raises(ValueError, match="Invalid label_class"):
        GroundTruthEntry.create(
            run_id="run_001",
            scenario_id="bad",
            incident_id="bad_1",
            label_class="NOT_A_CLASS",
            seed=1,
            injection_start_utc=t0,
            injection_end_utc=t1,
            topology_version="topo_4node_diamond_v1",
            topology_graph_path="testbed/topology_graph.json",
            affected_peers=[],
            affected_prefixes=[],
        )
