#!/usr/bin/env python3
"""Run a reproducible multi-scenario sequence against the FRR/BMP testbed.

Separates consecutive incidents with a configurable quiet cooldown interval so
each incident has unambiguous Ground Truth time boundaries.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.ground_truth import GroundTruthJournal
from testbed.scenarios.run_scenario import inject_scenario, wait_for_bgp_established

DEFAULT_SCENARIOS = [
    "PEER_FAILURE",
    "CLIENT_RECONNECT",
    "ROUTE_INSTABILITY",
    "POLICY_CHANGE",
    "TOPOLOGY_CHANGE",
    "NORMAL_CONVERGENCE",
    "NORMAL_BACKGROUND",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a sequence of controlled FRR BGP scenarios.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--cooldown-sec", type=float, default=3.0)
    parser.add_argument("--prefix-count", type=int, default=8)
    parser.add_argument("--flaps", type=int, default=3)
    parser.add_argument("--flap-interval-sec", type=float, default=1.0)
    parser.add_argument("--hold-down-sec", type=float, default=3.0)
    parser.add_argument("--journal", help="Optional explicit path for ground_truth.jsonl.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )
    journal_path = (
        Path(args.journal)
        if args.journal
        else Path("data/processed/frr_bmp") / args.run_id / "ground_truth.jsonl"
    )
    journal = GroundTruthJournal(journal_path)

    wait_for_bgp_established()
    time.sleep(2.0)

    results = []
    for idx, scenario in enumerate(args.scenarios):
        sc_seed = args.seed + idx
        entry = inject_scenario(
            scenario=scenario,
            run_id=args.run_id,
            seed=sc_seed,
            journal=journal,
            prefix_count=args.prefix_count,
            flaps=args.flaps,
            flap_interval_sec=args.flap_interval_sec,
            hold_down_sec=args.hold_down_sec,
            restore_after=True,
        )
        results.append(
            {
                "incident_id": entry.incident_id,
                "label_class": entry.label_class,
                "seed": entry.seed,
                "start_utc": entry.injection_start_utc,
                "end_utc": entry.injection_end_utc,
                "root_cause_node_id": entry.root_cause_node_id,
                "root_cause_edge_id": entry.root_cause_edge_id,
            }
        )
        if idx < len(args.scenarios) - 1:
            time.sleep(args.cooldown_sec)

    print(json.dumps({"run_id": args.run_id, "journal_path": str(journal_path), "incidents": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
