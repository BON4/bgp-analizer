#!/usr/bin/env python3
"""Correlate normalized BGP records and extract Observability-Aware Feature Vectors (Phase C).

Outputs Parquet and/or JSONL feature tables plus a provenance metadata JSON with
decomposed latency percentiles (`aggregation_wait_seconds`, `feature_extraction_latency_ms`)
and throughput (`records_per_second`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import load_normalized_records
from src.bgp.models import format_utc_iso
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.correlation.evaluation import compute_percentiles
from src.features.extractor import (
    FeatureExtractionConfig,
    export_feature_vectors,
    extract_features_from_correlation,
)
from src.ingestion.ripe_ris import compute_sha256, get_git_commit


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EventCorrelator + Observability-Aware Feature Extractor on normalized BGP records."
    )
    parser.add_argument("--input", required=True, help="Path to normalized .parquet or .jsonl file.")
    parser.add_argument("--output-dir", required=True, help="Output directory for feature tables and metadata.")
    parser.add_argument("--output-stem", default="features", help="Base filename without extension.")
    parser.add_argument("--format", choices=["jsonl", "parquet", "both"], default="both")
    parser.add_argument("--window-type", choices=["fixed", "sliding", "idle_time", "hybrid"], default="hybrid")
    parser.add_argument("--window-size", type=float, default=10.0, help="Window size / Δt_max in seconds.")
    parser.add_argument("--step", type=float, default=None, help="Step in seconds (for sliding windows).")
    parser.add_argument("--idle-timeout", type=float, default=2.0, help="Idle timeout τ_idle in seconds (idle_time/hybrid).")
    parser.add_argument("--grouping-key", choices=["peer", "global", "collector", "combined"], default="peer")
    parser.add_argument("--min-updates", type=int, default=1)
    parser.add_argument("--no-peer-state", action="store_true", help="Exclude peer_state records from correlation.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )

    records = load_normalized_records(args.input)

    wsize = None if args.window_type == "idle_time" else args.window_size
    step = args.step
    if args.window_type == "fixed":
        step = wsize
    elif args.window_type == "sliding" and step is None and wsize is not None:
        step = wsize / 2.0
    idle = args.idle_timeout if args.window_type in ("idle_time", "hybrid") else None

    c_cfg = CorrelatorConfig(
        window_type=args.window_type,
        window_size_seconds=wsize,
        step_seconds=step,
        idle_timeout_seconds=idle,
        grouping_key=args.grouping_key,
        min_updates=args.min_updates,
        include_peer_state_records=not args.no_peer_state,
        retain_member_records=True,
    )

    t_corr_start = time.perf_counter()
    corr_res = EventCorrelator(c_cfg).correlate(records)
    corr_elapsed = time.perf_counter() - t_corr_start

    t_feat_start = time.perf_counter()
    vectors = extract_features_from_correlation(corr_res, config=FeatureExtractionConfig())
    feat_elapsed = time.perf_counter() - t_feat_start

    written = export_feature_vectors(vectors, output_dir=args.output_dir, stem=args.output_stem, fmt=args.format)

    agg_waits = [v.aggregation_wait_seconds for v in vectors]
    feat_ms = [v.feature_extraction_latency_ms for v in vectors]
    total_elapsed = corr_elapsed + feat_elapsed

    meta = {
        "schema_version": "1.0",
        "generated_at_utc": format_utc_iso(datetime.now(timezone.utc)),
        "git_commit": get_git_commit(),
        "input_file": str(args.input),
        "input_sha256": compute_sha256(Path(args.input)),
        "correlator_config": {
            "window_type": c_cfg.window_type,
            "window_size_seconds": c_cfg.window_size_seconds,
            "step_seconds": c_cfg.step_seconds,
            "idle_timeout_seconds": c_cfg.idle_timeout_seconds,
            "grouping_key": c_cfg.grouping_key,
            "min_updates": c_cfg.min_updates,
            "include_peer_state_records": c_cfg.include_peer_state_records,
        },
        "correlator_stats": corr_res.stats.to_dict(),
        "feature_count": len(vectors),
        "performance": {
            "correlation_elapsed_seconds": round(corr_elapsed, 6),
            "feature_extraction_elapsed_seconds": round(feat_elapsed, 6),
            "total_elapsed_seconds": round(total_elapsed, 6),
            "throughput_records_per_second": round(len(records) / total_elapsed, 2) if total_elapsed > 0 else None,
        },
        "latency": {
            "aggregation_wait_seconds": compute_percentiles(agg_waits),
            "feature_extraction_latency_ms": compute_percentiles(feat_ms),
        },
        "outputs": {k: str(v) for k, v in written.items()},
    }

    meta_path = Path(args.output_dir) / f"{args.output_stem}.metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "metadata_path": str(meta_path),
                "feature_count": len(vectors),
                "performance": meta["performance"],
                "latency": meta["latency"],
                "outputs": meta["outputs"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
