#!/usr/bin/env python3
"""Read MRT BGP UPDATE files via CAIDA BGPStream, normalize, and export to JSONL/Parquet.

Also generates primary ingestion/normalization statistics and saves a provenance manifest.

Usage examples:
  # Using a download manifest (recommended for reproducibility)
  python scripts/preprocess/parse_mrt.py \
      --manifest data/manifests/ripe_ris_rrc00_20240115T000000Z_20240115T001000Z.json \
      --output-dir data/processed/ripe_ris \
      --format both

  # Using explicit local MRT files
  python scripts/preprocess/parse_mrt.py \
      --input-files data/raw/ripe_ris/rrc00/2024.01/updates.20240115.0000.gz \
      --collector rrc00 \
      --output-dir data/processed/ripe_ris \
      --format parquet
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import sys
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import write_jsonl, write_parquet
from src.bgp.models import format_utc_iso, parse_utc_iso
from src.ingestion.bgpstream_reader import (
    BGPStreamMRTReader,
    MRTReadStats,
    get_bgpstream_version,
)
from src.ingestion.ripe_ris import compute_sha256, get_git_commit
from src.metrics.exploration import ExplorationConfig, analyze_normalized_records
from src.normalization.mrt_adapter import MRTNormalizationStats, normalize_mrt_stream


def _load_yaml(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse MRT files via CAIDA BGPStream and export normalized BGP records."
    )
    parser.add_argument("--config", help="Optional YAML configuration file.")
    parser.add_argument("--manifest", help="Download provenance manifest JSON produced by download_ripe_ris.py.")
    parser.add_argument("--input-files", nargs="+", help="Explicit local MRT files to read via BGPStream singlefile.")
    parser.add_argument(
        "--use-broker",
        action="store_true",
        help="Read directly from CAIDA BGPStream broker instead of local MRT files.",
    )
    parser.add_argument("--collector", help="Collector ID (e.g. rrc00).")
    parser.add_argument("--project", default=None, help="BGPStream project (default: ris).")
    parser.add_argument("--start-utc", help="Optional start UTC timestamp filter (ISO-8601).")
    parser.add_argument("--end-utc", help="Optional end UTC timestamp filter (ISO-8601).")
    parser.add_argument("--output-dir", help="Directory for normalized outputs (default: data/processed/ripe_ris).")
    parser.add_argument("--output-stem", help="Base filename without extension for output files.")
    parser.add_argument(
        "--format",
        choices=["jsonl", "parquet", "both"],
        help="Output serialization format (jsonl, parquet, or both).",
    )
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on extracted records.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = _load_yaml(args.config)
    ing = cfg.get("ingestion", {})

    manifest_data: dict[str, Any] = {}
    if args.manifest:
        manifest_data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    collector = args.collector or manifest_data.get("collector") or ing.get("collector")
    project = args.project or manifest_data.get("project") or ing.get("project") or "ris"
    start_str = args.start_utc or manifest_data.get("requested_start_utc") or ing.get("start_time_utc")
    end_str = args.end_utc or manifest_data.get("requested_end_utc") or ing.get("end_time_utc")
    output_dir = Path(args.output_dir or ing.get("processed_dir") or "data/processed/ripe_ris")
    output_format = args.format or ing.get("output_format") or "parquet"
    max_records = args.max_records if args.max_records is not None else ing.get("max_records")

    start_utc = parse_utc_iso(start_str) if start_str else None
    end_utc = parse_utc_iso(end_str) if end_str else None

    reader = BGPStreamMRTReader()
    read_stats = MRTReadStats()
    norm_stats = MRTNormalizationStats()
    input_file_provenance: list[dict[str, Any]] = []

    if args.use_broker:
        if not collector or not start_utc or not end_utc:
            raise SystemExit("Error: --use-broker requires --collector, --start-utc, and --end-utc.")
        raw_iter = reader.read_broker(
            collector=collector,
            start_time_utc=start_utc,
            end_time_utc=end_utc,
            project=project,
            max_records=max_records,
            stats=read_stats,
        )
    else:
        local_files: list[Path] = []
        if args.input_files:
            local_files = [Path(p) for p in args.input_files]
        elif manifest_data:
            for item in manifest_data.get("files", []):
                if item.get("status") in ("downloaded", "reused_existing") and item.get("local_path"):
                    local_files.append(Path(item["local_path"]))
        else:
            raise SystemExit(
                "Error: specify --manifest, --input-files, or --use-broker."
            )

        if not local_files:
            raise SystemExit("Error: no readable MRT input files found.")

        for fp in sorted(local_files):
            input_file_provenance.append(
                {
                    "local_path": str(fp),
                    "size_bytes": fp.stat().st_size if fp.exists() else 0,
                    "sha256": compute_sha256(fp) if fp.exists() else "",
                }
            )

        raw_iter = reader.read_local_files(
            mrt_files=local_files,
            collector=collector,
            project=project,
            start_time_utc=start_utc,
            end_time_utc=end_utc,
            max_records=max_records,
            stats=read_stats,
        )

    records = normalize_mrt_stream(raw_iter, sort_deterministic=True, stats=norm_stats)

    # Determine output stem
    if args.output_stem:
        stem = args.output_stem
    else:
        coll_tag = (collector or "unknown").lower()
        if start_utc and end_utc:
            stem = f"{project}_{coll_tag}_{start_utc.strftime('%Y%m%dT%H%M%SZ')}_{end_utc.strftime('%Y%m%dT%H%M%SZ')}"
        else:
            stem = f"{project}_{coll_tag}_normalized"

    output_dir.mkdir(parents=True, exist_ok=True)
    written_outputs: dict[str, dict[str, Any]] = {}

    if output_format in ("jsonl", "both"):
        jsonl_path = output_dir / f"{stem}.jsonl"
        n_jsonl = write_jsonl(records, jsonl_path)
        written_outputs["jsonl"] = {
            "path": str(jsonl_path),
            "record_count": n_jsonl,
            "sha256": compute_sha256(jsonl_path),
            "size_bytes": jsonl_path.stat().st_size,
        }

    if output_format in ("parquet", "both"):
        parquet_path = output_dir / f"{stem}.parquet"
        n_parquet = write_parquet(records, parquet_path)
        written_outputs["parquet"] = {
            "path": str(parquet_path),
            "record_count": n_parquet,
            "sha256": compute_sha256(parquet_path),
            "size_bytes": parquet_path.stat().st_size,
        }

    # Primary exploratory summary
    primary_stats = analyze_normalized_records(
        records,
        config=ExplorationConfig(time_bin_seconds=10),
    ).summary

    provenance_report = {
        "schema_version": "1.0",
        "generated_at_utc": format_utc_iso(datetime.now(timezone.utc)),
        "source_type": "mrt",
        "project": project,
        "collector": collector,
        "requested_start_utc": format_utc_iso(start_utc) if start_utc else None,
        "requested_end_utc": format_utc_iso(end_utc) if end_utc else None,
        "max_records": max_records,
        "environment": {
            "git_commit": get_git_commit(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "pybgpstream_version": get_bgpstream_version(),
        },
        "source_manifest": args.manifest,
        "input_files": input_file_provenance,
        "read_stats": read_stats.to_dict(),
        "normalization_stats": norm_stats.to_dict(),
        "outputs": written_outputs,
        "primary_statistics": primary_stats["overview"],
        "field_availability": primary_stats["field_availability"],
        "causal_disclaimer": primary_stats["causal_disclaimer"],
    }

    meta_path = output_dir / f"{stem}.metadata.json"
    meta_path.write_text(json.dumps(provenance_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({"metadata_path": str(meta_path), "outputs": written_outputs, "primary_statistics": primary_stats["overview"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
