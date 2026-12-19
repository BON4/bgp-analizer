"""Integration test: Mock BGPStream MRT -> normalize -> Parquet/JSONL -> explore -> correlate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.bgp.io import load_normalized_records, write_jsonl, write_parquet
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.ingestion.bgpstream_reader import BGPStreamMRTReader, MRTReadStats
from src.metrics.exploration import ExplorationConfig, analyze_normalized_records, export_exploration_report
from src.normalization.mrt_adapter import MRTNormalizationStats, normalize_mrt_stream


@dataclass
class _FakeBGPElem:
    time: float
    type: str
    peer_asn: int | None
    peer_address: str | None
    collector: str
    project: str
    fields: dict[str, Any]
    status: str = "valid"


class _FakeBGPStream:
    def __init__(self, elems: list[_FakeBGPElem]) -> None:
        self._elems = elems
        self.options: dict[tuple[str, str], str] = {}

    def set_data_interface_option(self, iface: str, key: str, value: str) -> None:
        self.options[(iface, key)] = value

    def __iter__(self):
        return iter(self._elems)


class _FakeBGPStreamModule:
    def __init__(self, elems: list[_FakeBGPElem]) -> None:
        self._elems = elems

    def BGPStream(self, **kwargs: Any) -> _FakeBGPStream:
        return _FakeBGPStream(self._elems)


def test_full_mrt_to_correlation_pipeline_determinism(tmp_path: Path) -> None:
    fake_mrt = tmp_path / "updates.20240115.0000.gz"
    fake_mrt.write_bytes(b"placeholder")

    base_epoch = datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    elems = [
        _FakeBGPElem(
            time=base_epoch + 5.0,
            type="A",
            peer_asn=3356,
            peer_address="192.0.2.10",
            collector="rrc00",
            project="ris",
            fields={"prefix": "203.0.113.0/24", "as-path": "3356 174 64512", "next-hop": "192.0.2.10"},
        ),
        _FakeBGPElem(
            time=base_epoch + 2.0,  # out of order relative to first elem
            type="A",
            peer_asn=3356,
            peer_address="192.0.2.10",
            collector="rrc00",
            project="ris",
            fields={"prefix": "203.0.113.0/24", "as-path": "3356 64512", "next-hop": "192.0.2.10"},
        ),
        _FakeBGPElem(
            time=base_epoch + 8.0,
            type="W",
            peer_asn=3356,
            peer_address="192.0.2.10",
            collector="rrc00",
            project="ris",
            fields={"prefix": "203.0.113.0/24"},
        ),
        _FakeBGPElem(
            time=base_epoch + 15.0,
            type="A",
            peer_asn=64501,
            peer_address="192.0.2.20",
            collector="rrc00",
            project="ris",
            fields={"prefix": "198.51.100.0/24", "as-path": "64501 64599", "next-hop": "192.0.2.20"},
        ),
    ]

    reader = BGPStreamMRTReader(bgpstream_module=_FakeBGPStreamModule(elems))
    read_stats = MRTReadStats()
    norm_stats = MRTNormalizationStats()

    raw_elems = list(
        reader.read_local_files(
            mrt_files=[fake_mrt],
            collector="rrc00",
            project="ris",
            start_time_utc=datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc),
            end_time_utc=datetime(2024, 1, 15, 0, 1, 0, tzinfo=timezone.utc),
            stats=read_stats,
        )
    )
    records = normalize_mrt_stream(raw_elems, sort_deterministic=True, stats=norm_stats)

    # Record balance check
    assert read_stats.total_elems_seen == 4
    assert read_stats.elems_emitted == 4
    assert norm_stats.input_elems == 4
    assert norm_stats.output_records == 4

    # Persist both JSONL and Parquet and verify identical reload
    jsonl_path = tmp_path / "out.jsonl"
    parquet_path = tmp_path / "out.parquet"
    write_jsonl(records, jsonl_path)
    write_parquet(records, parquet_path)

    from_jsonl = load_normalized_records(jsonl_path)
    from_parquet = load_normalized_records(parquet_path)
    assert from_jsonl == from_parquet == records

    # Exploratory analysis
    exp_res = analyze_normalized_records(from_parquet, config=ExplorationConfig(time_bin_seconds=10))
    assert exp_res.summary["overview"]["announcement_count"] == 3
    assert exp_res.summary["overview"]["withdrawal_count"] == 1
    assert exp_res.summary["as_path_changes"]["total_as_path_transitions"] == 1
    artifacts = export_exploration_report(exp_res, tmp_path / "analysis", generate_plots=True)
    assert artifacts["plot_updates_timeseries"].exists()

    # Correlator (fixed & sliding)
    fixed_res = EventCorrelator(
        CorrelatorConfig(window_type="fixed", window_size_seconds=10.0, grouping_key="peer")
    ).correlate(from_parquet)
    assert fixed_res.stats.windows_emitted == 2
    assert fixed_res.events[0].update_count == 3
    assert fixed_res.events[1].update_count == 1

    # CLI scripts smoke test (explore_bgp.py & run_correlator.py)
    from scripts.analyze.explore_bgp import main as explore_main
    from scripts.analyze.run_correlator import main as corr_main

    cli_analysis_dir = tmp_path / "cli_analysis"
    assert explore_main(["--input", str(parquet_path), "--output-dir", str(cli_analysis_dir), "--no-plots"]) == 0
    assert (cli_analysis_dir / "summary.json").exists()

    cli_corr_dir = tmp_path / "cli_corr"
    assert (
        corr_main(
            [
                "--input",
                str(parquet_path),
                "--output-dir",
                str(cli_corr_dir),
                "--window-type",
                "sliding",
                "--window-size",
                "10",
                "--step",
                "5",
                "--grouping-key",
                "peer",
            ]
        )
        == 0
    )
    assert (cli_corr_dir / "correlation_summary.json").exists()
