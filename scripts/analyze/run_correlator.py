#!/usr/bin/env python3
"""Run Stage 1 EventCorrelator (fixed / sliding windows) on normalized BGP records.

Outputs correlated logical events (without causal classification) to JSONL, CSV, and summary JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import load_normalized_records
from src.correlation.correlator import CorrelatorConfig, EventCorrelator


def _load_yaml(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 EventCorrelator (fixed and sliding windows) on normalized BGP records."
    )
    parser.add_argument("--input", required=True, help="Path to normalized .parquet or .jsonl file.")
    parser.add_argument("--config", help="Optional YAML config defining one or more correlation methods.")
    parser.add_argument("--output-dir", help="Directory for correlated events outputs.")
    parser.add_argument("--window-type", choices=["fixed", "sliding", "idle_time", "hybrid"], default=None)
    parser.add_argument("--window-size", type=float, default=None, help="Window size / Δt_max in seconds (e.g. 1, 5, 10, 30).")
    parser.add_argument("--step", type=float, default=None, help="Step in seconds (for sliding windows).")
    parser.add_argument("--idle-timeout", type=float, default=None, help="Idle timeout τ_idle in seconds (for idle_time and hybrid windows).")
    parser.add_argument(
        "--grouping-key",
        choices=["peer", "global", "collector", "combined"],
        default=None,
    )
    parser.add_argument("--min-updates", type=int, default=1)
    parser.add_argument(
        "--include-peer-state",
        action="store_true",
        help="Include BMP/MRT peer_state events in correlated windows.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = _load_yaml(args.config)
    corr_cfg_block = cfg.get("correlation", {})
    output_dir = Path(args.output_dir or corr_cfg_block.get("output_dir") or "experiments/results/correlation")
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_normalized_records(args.input)

    methods: list[tuple[str, CorrelatorConfig]] = []
    if args.window_type or args.window_size or args.idle_timeout or not corr_cfg_block.get("methods"):
        wtype = args.window_type or "fixed"
        wsize = args.window_size if args.window_size is not None else (None if wtype == "idle_time" else 10.0)
        step = args.step if args.step is not None else (wsize if wtype == "fixed" else (wsize / 2.0 if wtype == "sliding" and wsize else None))
        idle = args.idle_timeout if args.idle_timeout is not None else (2.0 if wtype in ("idle_time", "hybrid") else None)
        gkey = args.grouping_key or "peer"
        tag = f"{int(wsize) if wsize and wsize.is_integer() else wsize}s" if wsize else f"idle{idle:g}s"
        name = f"{wtype}_{tag}_{gkey}"
        methods.append(
            (
                name,
                CorrelatorConfig(
                    window_type=wtype,
                    window_size_seconds=wsize,
                    step_seconds=step,
                    idle_timeout_seconds=idle,
                    grouping_key=gkey,
                    min_updates=args.min_updates,
                    include_peer_state_records=args.include_peer_state,
                ),
            )
        )
    else:
        for item in corr_cfg_block["methods"]:
            name = str(item["name"])
            methods.append(
                (
                    name,
                    CorrelatorConfig(
                        window_type=str(item["window_type"]),
                        window_size_seconds=float(item["window_size_seconds"]) if item.get("window_size_seconds") is not None else None,
                        step_seconds=float(item["step_seconds"]) if item.get("step_seconds") is not None else None,
                        idle_timeout_seconds=float(item["idle_timeout_seconds"]) if item.get("idle_timeout_seconds") is not None else None,
                        grouping_key=str(item.get("grouping_key", "peer")),
                        min_updates=int(item.get("min_updates", 1)),
                        include_peer_state_records=bool(item.get("include_peer_state_records", args.include_peer_state)),
                    ),
                )
            )

    run_summaries: dict[str, Any] = {}
    for name, c_cfg in methods:
        correlator = EventCorrelator(c_cfg)
        result = correlator.correlate(records)

        jsonl_path = output_dir / f"{name}_events.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for ev in result.events:
                fh.write(json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")

        csv_rows = []
        for ev in result.events:
            d = ev.to_dict()
            d["source_types"] = ",".join(d["source_types"])
            d["source_ids"] = ",".join(d["source_ids"])
            d["collectors"] = ",".join(d["collectors"])
            d["missing_prefix_count"] = d["data_quality"]["missing_prefix_count"]
            d["missing_as_path_count"] = d["data_quality"]["missing_as_path_count"]
            d["missing_peer_state_count"] = d["data_quality"]["missing_peer_state_count"]
            del d["data_quality"]
            csv_rows.append(d)

        csv_path = output_dir / f"{name}_events.csv"
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

        update_counts = [ev.update_count for ev in result.events]
        run_summaries[name] = {
            "config": {
                "window_type": c_cfg.window_type,
                "window_size_seconds": c_cfg.window_size_seconds,
                "step_seconds": c_cfg.step_seconds,
                "grouping_key": c_cfg.grouping_key,
                "min_updates": c_cfg.min_updates,
            },
            "stats": result.stats.to_dict(),
            "max_updates_in_window": max(update_counts) if update_counts else 0,
            "mean_updates_per_window": (sum(update_counts) / len(update_counts)) if update_counts else None,
            "jsonl_path": str(jsonl_path),
            "csv_path": str(csv_path),
        }

    summary_path = output_dir / "correlation_summary.json"
    summary_path.write_text(json.dumps(run_summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), "methods": run_summaries}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
