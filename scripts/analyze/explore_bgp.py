#!/usr/bin/env python3
"""Run exploratory analysis on normalized BGP records (.parquet or .jsonl).

Generates summary.json, CSV tables (timeseries, bursts, top prefixes, top peers,
AS_PATH changes), and matplotlib plots.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import load_normalized_records
from src.metrics.exploration import (
    ExplorationConfig,
    analyze_normalized_records,
    export_exploration_report,
)


def _load_yaml(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exploratory analysis of normalized BGP records (non-causal descriptive analytics)."
    )
    parser.add_argument("--input", required=True, help="Path to normalized .parquet or .jsonl file.")
    parser.add_argument("--config", help="Optional YAML configuration file.")
    parser.add_argument("--output-dir", help="Directory for CSV/JSON reports and plots.")
    parser.add_argument("--time-bin-seconds", type=int, help="Time bin size in seconds (default: 10).")
    parser.add_argument("--no-plots", action="store_true", help="Skip matplotlib PNG generation.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = _load_yaml(args.config)
    ana = cfg.get("analysis", {})

    output_dir = Path(args.output_dir or ana.get("output_dir") or "experiments/results/analysis")
    bin_sec = int(args.time_bin_seconds or ana.get("time_bin_seconds") or 10)
    z_thresholds = tuple(float(x) for x in ana.get("burst_zscore_thresholds", [3.0, 5.0, 10.0]))
    abs_thresholds = tuple(int(x) for x in ana.get("burst_abs_thresholds", [500, 1000, 5000]))
    top_n_prefixes = int(ana.get("top_n_prefixes", 20))
    top_n_peers = int(ana.get("top_n_peers", 20))

    records = load_normalized_records(args.input)

    # Load sibling metadata if available for provenance chaining
    input_path = Path(args.input)
    meta_candidate = input_path.with_suffix(".metadata.json")
    provenance: dict[str, Any] = {"input_file": str(input_path)}
    if meta_candidate.exists():
        provenance["preprocess_metadata"] = str(meta_candidate)

    exp_cfg = ExplorationConfig(
        time_bin_seconds=bin_sec,
        burst_zscore_thresholds=z_thresholds,
        burst_abs_thresholds=abs_thresholds,
        top_n_prefixes=top_n_prefixes,
        top_n_peers=top_n_peers,
    )
    result = analyze_normalized_records(records, config=exp_cfg, provenance=provenance)
    artifacts = export_exploration_report(result, output_dir=output_dir, generate_plots=not args.no_plots)

    print(
        json.dumps(
            {
                "overview": result.summary["overview"],
                "observed_bursts_counts": result.summary["observed_bursts"]["by_threshold"],
                "as_path_changes": result.summary["as_path_changes"],
                "artifacts": {k: str(v) for k, v in artifacts.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
