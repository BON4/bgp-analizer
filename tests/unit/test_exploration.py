"""Unit tests for exploratory analysis tools (timeseries, IAT, bursts, recurrence, AS_PATH changes)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from src.bgp.models import NormalizedBGPRecord
from src.metrics.exploration import (
    ExplorationConfig,
    analyze_normalized_records,
    export_exploration_report,
)


def _rec(
    offset_sec: float,
    record_type: str = "announcement",
    peer_addr: str = "192.0.2.1",
    peer_asn: int = 64500,
    prefix: str = "203.0.113.0/24",
    as_path: list[int] | None = None,
) -> NormalizedBGPRecord:
    base = datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc)
    return NormalizedBGPRecord(
        timestamp=base + timedelta(seconds=offset_sec),
        source_type="mrt",
        source_id="ris:rrc00:synthetic",
        collector_id="rrc00",
        peer_asn=peer_asn,
        peer_address=peer_addr,
        peer_state=None,
        record_type=record_type,
        prefix=prefix,
        as_path=as_path,
        next_hop=peer_addr if record_type == "announcement" else None,
    )


def test_exploration_metrics_as_path_changes_and_bursts(tmp_path: Path) -> None:
    records: list[NormalizedBGPRecord] = []
    # Quiet background: 1 update every 10s for 5 bins (t=0,10,20,30,40)
    for idx, t in enumerate([0, 10, 20, 30, 40]):
        records.append(_rec(float(t), "announcement", prefix=f"198.51.100.{idx}/32", as_path=[64500, 64510]))

    # Burst bin at t=50..55: 15 updates including repeated prefix & AS_PATH transitions
    records.append(_rec(50.0, "announcement", prefix="203.0.113.0/24", as_path=[64500, 64510, 64520]))
    # Transit path change (same origin 64520)
    records.append(_rec(51.0, "announcement", prefix="203.0.113.0/24", as_path=[64500, 64511, 64520]))
    # Withdrawal (as_path=None) should NOT count as an AS_PATH transition
    records.append(_rec(52.0, "withdrawal", prefix="203.0.113.0/24", as_path=None))
    # Origin AS change (origin 64520 -> 64599)
    records.append(_rec(53.0, "announcement", prefix="203.0.113.0/24", as_path=[64500, 64511, 64599]))
    for i in range(11):
        records.append(_rec(54.0, "announcement", peer_addr="192.0.2.2", peer_asn=64501, prefix=f"203.0.113.{i}/32", as_path=[64501, 64530]))

    cfg = ExplorationConfig(
        time_bin_seconds=10,
        burst_zscore_thresholds=(3.0,),
        burst_abs_thresholds=(10,),
    )
    res = analyze_normalized_records(records, config=cfg)

    ov = res.summary["overview"]
    assert ov["total_records"] == 20
    assert ov["announcement_count"] == 19
    assert ov["withdrawal_count"] == 1
    assert ov["unique_peer_count"] == 2

    # AS_PATH transitions: 2 transitions total (1 transit-only + 1 origin change)
    as_ch = res.summary["as_path_changes"]
    assert as_ch["total_as_path_transitions"] == 2
    assert as_ch["total_origin_as_changes"] == 1
    assert as_ch["transit_only_path_changes"] == 1

    # Observed burst detected at t=50..60 with non-causal disclaimer
    assert res.summary["observed_bursts"]["by_threshold"]["updates_per_bin>=10"] == 1
    assert "MUST NOT be interpreted" in res.summary["observed_bursts"]["causal_interpretation"]

    # Peer state missing on all MRT records
    assert res.summary["field_availability"]["peer_state"]["observed_count"] == 0
    assert res.summary["field_availability"]["peer_state"]["missing_count"] == 20

    # Export CSV/JSON/PNG artifacts cleanly
    artifacts = export_exploration_report(res, output_dir=tmp_path / "report", generate_plots=True)
    for artifact_path in artifacts.values():
        assert artifact_path.exists()
        assert artifact_path.stat().st_size > 0

    loaded_summary = json.loads(artifacts["summary_json"].read_text(encoding="utf-8"))
    assert loaded_summary["overview"]["total_records"] == 20


def test_exploration_empty_records_no_division_by_zero(tmp_path: Path) -> None:
    res = analyze_normalized_records([], config=ExplorationConfig(time_bin_seconds=10))
    assert res.summary["overview"]["total_records"] == 0
    assert res.summary["overview"]["withdrawal_announcement_ratio"] is None
    assert res.summary["inter_arrival_time"]["mean_seconds"] is None
    assert res.summary["prefix_recurrence"]["prefixes_ge_2_fraction"] is None
    artifacts = export_exploration_report(res, output_dir=tmp_path / "empty_report", generate_plots=True)
    for artifact_path in artifacts.values():
        assert artifact_path.exists()
