"""Unit tests for MRT -> NormalizedBGPRecord adapter."""

from __future__ import annotations

from src.bgp.models import RawMRTElem
from src.normalization.mrt_adapter import MRTNormalizationStats, normalize_mrt_elem, normalize_mrt_stream


def test_mrt_adapter_announcement_and_withdrawal_observability() -> None:
    stats = MRTNormalizationStats()
    ann = RawMRTElem(
        timestamp_epoch=1705276801.0,
        collector="rrc00",
        project="ris",
        source_file="/data/raw/updates.20240115.0000.gz",
        elem_type="A",
        peer_asn=3356,
        peer_address="192.0.2.10",
        prefix="203.0.113.0/24",
        as_path_raw="3356 174 64512",
        next_hop="192.0.2.10",
        communities=["3356:100"],
    )
    wd = RawMRTElem(
        timestamp_epoch=1705276802.0,
        collector="rrc00",
        project="ris",
        source_file="/data/raw/updates.20240115.0000.gz",
        elem_type="W",
        peer_asn=3356,
        peer_address="192.0.2.10",
        prefix="203.0.113.0/24",
        as_path_raw=None,
        next_hop=None,
    )

    rec_a = normalize_mrt_elem(ann, stats=stats)
    rec_w = normalize_mrt_elem(wd, stats=stats)

    assert rec_a.source_type == "mrt"
    assert rec_a.record_type == "announcement"
    assert rec_a.peer_state is None
    assert "peer_state" in rec_a.missing_fields
    assert rec_a.as_path == [3356, 174, 64512]
    assert rec_a.next_hop == "192.0.2.10"

    assert rec_w.source_type == "mrt"
    assert rec_w.record_type == "withdrawal"
    assert rec_w.as_path is None
    assert rec_w.next_hop is None
    assert rec_w.peer_state is None
    assert "as_path" in rec_w.missing_fields
    assert "next_hop" in rec_w.missing_fields
    assert "peer_state" in rec_w.missing_fields

    assert stats.input_elems == 2
    assert stats.output_records == 2
    assert stats.announcements == 1
    assert stats.withdrawals == 1


def test_mrt_adapter_invalid_prefix_and_determinism() -> None:
    e1 = RawMRTElem(
        timestamp_epoch=1705276805.0,
        collector="rrc00",
        project="ris",
        source_file="updates.20240115.0000.gz",
        elem_type="A",
        peer_asn=64500,
        peer_address="192.0.2.1",
        prefix="invalid-prefix",
        as_path_raw="64500 bad_asn 64501",
        next_hop="192.0.2.1",
    )
    e2 = RawMRTElem(
        timestamp_epoch=1705276801.0,
        collector="rrc00",
        project="ris",
        source_file="updates.20240115.0000.gz",
        elem_type="W",
        peer_asn=64500,
        peer_address="192.0.2.1",
        prefix="198.51.100.0/24",
        as_path_raw=None,
        next_hop=None,
    )

    stats1 = MRTNormalizationStats()
    out1 = normalize_mrt_stream([e1, e2], sort_deterministic=True, stats=stats1)
    out2 = normalize_mrt_stream([e2, e1], sort_deterministic=True)

    assert out1 == out2
    assert out1[0].timestamp < out1[1].timestamp
    assert out1[1].prefix is None
    assert out1[1].attributes["invalid_prefix_raw"] == "invalid-prefix"
    assert stats1.invalid_prefix_count == 1
    assert stats1.malformed_as_path_count == 1
