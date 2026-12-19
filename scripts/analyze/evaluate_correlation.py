#!/usr/bin/env python3
"""Experiment E2 replay benchmark: compare fixed, sliding, idle_time, and hybrid correlation.

Evaluates a grid of windowing methods on normalized BGP data:
- If `--ground-truth` is provided (FRR/BMP contour), computes segmentation quality
  (incident recall, missed incidents, fragmentation, false merges) and honest
  end-to-end correlation latency (p50/p95/p99).
- Without `--ground-truth` (public RIPE RIS / RouteViews contour), computes window
  count/size distributions, aggregation_wait percentiles, feature extraction latency,
  and replay throughput without making any causal claims.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import load_normalized_records
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.correlation.evaluation import compute_percentiles, evaluate_correlation_against_ground_truth
from src.features.extractor import FeatureExtractionConfig, extract_features_from_correlation
from src.ingestion.ground_truth import GroundTruthJournal


def default_e2_grid(grouping_key: str = "peer", include_peer_state: bool = True) -> list[tuple[str, CorrelatorConfig]]:
    """Standard SPEC.md candidate grid: Δt ∈ {1, 5, 10, 30}s, sliding, idle_time, hybrid."""
    return [
        (
            f"fixed_1s_{grouping_key}",
            CorrelatorConfig(window_type="fixed", window_size_seconds=1.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"fixed_5s_{grouping_key}",
            CorrelatorConfig(window_type="fixed", window_size_seconds=5.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"fixed_10s_{grouping_key}",
            CorrelatorConfig(window_type="fixed", window_size_seconds=10.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"fixed_30s_{grouping_key}",
            CorrelatorConfig(window_type="fixed", window_size_seconds=30.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"sliding_5s_step2.5s_{grouping_key}",
            CorrelatorConfig(window_type="sliding", window_size_seconds=5.0, step_seconds=2.5, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"sliding_10s_step5s_{grouping_key}",
            CorrelatorConfig(window_type="sliding", window_size_seconds=10.0, step_seconds=5.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"idle_1s_{grouping_key}",
            CorrelatorConfig(window_type="idle_time", window_size_seconds=None, idle_timeout_seconds=1.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"idle_2s_{grouping_key}",
            CorrelatorConfig(window_type="idle_time", window_size_seconds=None, idle_timeout_seconds=2.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"idle_5s_{grouping_key}",
            CorrelatorConfig(window_type="idle_time", window_size_seconds=None, idle_timeout_seconds=5.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"hybrid_idle2s_max10s_{grouping_key}",
            CorrelatorConfig(window_type="hybrid", window_size_seconds=10.0, idle_timeout_seconds=2.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
        (
            f"hybrid_idle2s_max30s_{grouping_key}",
            CorrelatorConfig(window_type="hybrid", window_size_seconds=30.0, idle_timeout_seconds=2.0, grouping_key=grouping_key, include_peer_state_records=include_peer_state, retain_member_records=True),
        ),
    ]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment E2 correlation & replay benchmark.")
    parser.add_argument("--input", required=True, help="Normalized .parquet or .jsonl file.")
    parser.add_argument("--ground-truth", help="Optional FRR/BMP ground_truth.jsonl for segmentation evaluation.")
    parser.add_argument("--grouping-key", choices=["peer", "global", "collector", "combined"], default="global")
    parser.add_argument("--output-dir", required=True, help="Output directory for E2 CSV/JSON reports.")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature extraction (faster on 1M+ MRT replay).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s")

    records = load_normalized_records(args.input)
    gt_entries = GroundTruthJournal(args.ground_truth).read_all() if args.ground_truth else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = default_e2_grid(grouping_key=args.grouping_key, include_peer_state=True)
    full_report: dict[str, Any] = {
        "input_file": str(args.input),
        "input_record_count": len(records),
        "ground_truth_file": str(args.ground_truth) if args.ground_truth else None,
        "grouping_key": args.grouping_key,
        "methods": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for name, cfg in grid:
        if args.skip_features:
            cfg = CorrelatorConfig(
                window_type=cfg.window_type,
                window_size_seconds=cfg.window_size_seconds,
                step_seconds=cfg.step_seconds,
                idle_timeout_seconds=cfg.idle_timeout_seconds,
                grouping_key=cfg.grouping_key,
                min_updates=cfg.min_updates,
                include_peer_state_records=cfg.include_peer_state_records,
                retain_member_records=False,
            )

        t0 = time.perf_counter()
        res = EventCorrelator(cfg).correlate(records)
        corr_sec = time.perf_counter() - t0

        feat_sec = 0.0
        vectors = None
        if not args.skip_features:
            t1 = time.perf_counter()
            vectors = extract_features_from_correlation(res, config=FeatureExtractionConfig())
            feat_sec = time.perf_counter() - t1

        total_sec = corr_sec + feat_sec
        throughput = len(records) / total_sec if total_sec > 0 else 0.0
        agg_stats = compute_percentiles([e.aggregation_wait_seconds for e in res.events])
        upd_stats = compute_percentiles([float(e.update_count) for e in res.events])

        entry: dict[str, Any] = {
            "window_type": cfg.window_type,
            "window_size_seconds": cfg.window_size_seconds,
            "step_seconds": cfg.step_seconds,
            "idle_timeout_seconds": cfg.idle_timeout_seconds,
            "grouping_key": cfg.grouping_key,
            "windows_emitted": len(res.events),
            "correlation_elapsed_sec": round(corr_sec, 6),
            "feature_elapsed_sec": round(feat_sec, 6),
            "throughput_records_per_sec": round(throughput, 2),
            "aggregation_wait_seconds": agg_stats,
            "updates_per_window": upd_stats,
        }

        row: dict[str, Any] = {
            "method": name,
            "window_type": cfg.window_type,
            "window_size_s": cfg.window_size_seconds,
            "step_s": cfg.step_seconds,
            "idle_timeout_s": cfg.idle_timeout_seconds,
            "grouping_key": cfg.grouping_key,
            "windows_emitted": len(res.events),
            "agg_wait_p50_s": agg_stats["p50"],
            "agg_wait_p95_s": agg_stats["p95"],
            "throughput_rec_s": round(throughput, 1),
        }

        if gt_entries is not None:
            e2 = evaluate_correlation_against_ground_truth(
                events=res.events,
                ground_truth=gt_entries,
                feature_vectors=vectors,
            )
            entry["ground_truth_eval"] = e2
            seg = e2["segmentation"]
            lat = e2["latency"]
            row.update(
                {
                    "incident_recall": seg["incident_recall"],
                    "missed_incidents": seg["missed_incidents"],
                    "fragmented_incidents": seg["fragmented_incidents"],
                    "mean_win_per_incident": seg["mean_windows_per_matched_incident"],
                    "false_merge_windows": seg["false_merge_windows"],
                    "e2e_corr_lat_p50_s": lat["end_to_end_correlation_latency_seconds"]["p50"],
                    "e2e_corr_lat_p95_s": lat["end_to_end_correlation_latency_seconds"]["p95"],
                    "feat_lat_p95_ms": lat["feature_extraction_latency_ms"]["p95"],
                }
            )

        full_report["methods"][name] = entry
        csv_rows.append(row)

    json_path = out_dir / "e2_correlation_report.json"
    json_path.write_text(json.dumps(full_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = out_dir / "e2_correlation_comparison.csv"
    df = pd.DataFrame(csv_rows)
    df.to_csv(csv_path, index=False)

    print(df.to_string(index=False))
    print(f"\nSaved E2 reports to {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
