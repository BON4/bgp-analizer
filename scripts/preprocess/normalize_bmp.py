#!/usr/bin/env python3
"""Normalize decoded BMP JSONL from the Go BMP collector into canonical JSONL/Parquet.

Writes full provenance metadata (raw .bmpraw SHA-256, decoded JSONL SHA-256,
normalization balance stats, field availability, and git commit).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import write_jsonl, write_parquet
from src.bgp.models import format_utc_iso
from src.ingestion.ripe_ris import compute_sha256, get_git_commit
from src.metrics.exploration import ExplorationConfig, analyze_normalized_records
from src.normalization.bmp_adapter import (
    BMPNormalizationStats,
    normalize_bmp_stream,
    read_decoded_bmp_jsonl,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adapt Go BMP collector JSONL into canonical NormalizedBGPRecord (JSONL/Parquet)."
    )
    parser.add_argument("--input", required=True, help="Path to decoded_bmp.jsonl from cmd/bmp-collector.")
    parser.add_argument("--raw-bmp", help="Optional path to immutable session.bmpraw for SHA-256 provenance.")
    parser.add_argument("--output-dir", required=True, help="Directory for normalized outputs.")
    parser.add_argument("--output-stem", default="bmp_normalized", help="Base filename without extension.")
    parser.add_argument("--source-id-prefix", default="frr_bmp", help="Prefix for NormalizedBGPRecord.source_id.")
    parser.add_argument(
        "--policy-view",
        choices=["pre_policy", "post_policy", "both"],
        default="pre_policy",
        help="Which Adj-RIB-In view to keep from dual pre/post-policy BMP feeds (default: pre_policy).",
    )
    parser.add_argument(
        "--timestamp-mode",
        choices=["collector_receive", "bmp_header"],
        default="collector_receive",
        help="Timestamp source: collector_receive (default, avoids FRR route-uptime header timestamps) or bmp_header.",
    )
    parser.add_argument(
        "--include-control-events",
        action="store_true",
        help="Include BMP initiation/termination/end_of_rib/stats_report events.",
    )
    parser.add_argument("--format", choices=["jsonl", "parquet", "both"], default="both")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = BMPNormalizationStats()
    records = normalize_bmp_stream(
        read_decoded_bmp_jsonl(input_path),
        source_id_prefix=args.source_id_prefix,
        policy_view=args.policy_view,
        timestamp_mode=args.timestamp_mode,
        include_control_events=args.include_control_events,
        sort_deterministic=True,
        stats=stats,
    )

    outputs: dict[str, dict[str, Any]] = {}
    if args.format in ("jsonl", "both"):
        jp = output_dir / f"{args.output_stem}.jsonl"
        n = write_jsonl(records, jp)
        outputs["jsonl"] = {
            "path": str(jp),
            "record_count": n,
            "sha256": compute_sha256(jp),
            "size_bytes": jp.stat().st_size,
        }
    if args.format in ("parquet", "both"):
        pp = output_dir / f"{args.output_stem}.parquet"
        n = write_parquet(records, pp)
        outputs["parquet"] = {
            "path": str(pp),
            "record_count": n,
            "sha256": compute_sha256(pp),
            "size_bytes": pp.stat().st_size,
        }

    exp = analyze_normalized_records(records, config=ExplorationConfig(time_bin_seconds=5))

    raw_prov: Optional[dict[str, Any]] = None
    if args.raw_bmp and Path(args.raw_bmp).exists():
        rp = Path(args.raw_bmp)
        raw_prov = {
            "path": str(rp),
            "size_bytes": rp.stat().st_size,
            "sha256": compute_sha256(rp),
        }

    metadata = {
        "schema_version": "1.0",
        "generated_at_utc": format_utc_iso(datetime.now(timezone.utc)),
        "source_type": "bmp",
        "policy_view": args.policy_view,
        "include_control_events": args.include_control_events,
        "input_decoded_bmp": {
            "path": str(input_path),
            "size_bytes": input_path.stat().st_size,
            "sha256": compute_sha256(input_path),
        },
        "raw_bmp_archive": raw_prov,
        "environment": {
            "git_commit": get_git_commit(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "normalization_stats": stats.to_dict(),
        "outputs": outputs,
        "overview": exp.summary["overview"],
        "field_availability": exp.summary["field_availability"],
    }

    meta_path = output_dir / f"{args.output_stem}.metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "metadata_path": str(meta_path),
                "normalization_stats": stats.to_dict(),
                "outputs": outputs,
                "overview": exp.summary["overview"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
