#!/usr/bin/env python3
"""Collect a multi-seed, parameterized FRR/BMP laboratory dataset for Phases D & E.

Runs multiple independent scenarios with varied seeds and intensities (prefix_count,
flaps, hold_down_sec) inside a single BMP capture session or per-seed sessions so
that every incident has an independent `incident_id` and `seed_group` for leak-free
group-aware train/validation/test splitting.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.ground_truth import GroundTruthJournal
from testbed.scenarios.run_scenario import inject_scenario, wait_for_bgp_established

KNOWN_CLASSES = [
    "PEER_FAILURE",
    "CLIENT_RECONNECT",
    "ROUTE_INSTABILITY",
    "POLICY_CHANGE",
    "TOPOLOGY_CHANGE",
    "NORMAL_CONVERGENCE",
    "NORMAL_BACKGROUND",
]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect multi-seed FRR/BMP dataset with Ground Truth.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--num-rounds", type=int, default=6, help="Number of independent full-class rounds (default: 6).")
    parser.add_argument("--base-seed", type=int, default=100)
    parser.add_argument("--include-e8-unknown", type=int, default=3, help="Number of E8 compound UNKNOWN incidents to append.")
    parser.add_argument("--cooldown-sec", type=float, default=3.5)
    parser.add_argument("--post-quiet-sec", type=float, default=3.0)
    parser.add_argument("--topo6", action="store_true", help="Target the 6-node E7 topology (r1..r6, remote link r2-r5).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s")

    journal_path = Path("data/processed/frr_bmp") / args.run_id / "ground_truth.jsonl"
    journal = GroundTruthJournal(journal_path)

    if args.topo6:
        containers = ("bgp-poc-r1", "bgp-poc-r2", "bgp-poc-r3", "bgp-poc-r4", "bgp-poc-r5", "bgp-poc-r6")
        topo_graph = REPO_ROOT / "testbed" / "topology_graph_6node.json"
        remote_nbr = "10.100.25.15"
        remote_edge = "r2-r5"
    else:
        containers = ("bgp-poc-r1", "bgp-poc-r2", "bgp-poc-r3", "bgp-poc-r4")
        topo_graph = REPO_ROOT / "testbed" / "topology_graph.json"
        remote_nbr = "10.100.24.14"
        remote_edge = "r2-r4"

    wait_for_bgp_established(containers=containers)
    time.sleep(2.5)

    summary = []
    for round_idx in range(args.num_rounds):
        round_seed = args.base_seed + round_idx * 10
        rng = random.Random(round_seed)
        order = list(KNOWN_CLASSES)
        rng.shuffle(order)

        prefix_count = rng.choice([4, 6, 8, 10, 12])
        flaps = rng.choice([2, 3, 4])
        flap_interval = rng.choice([0.7, 0.9, 1.1])
        hold_down = rng.choice([2.0, 2.5, 3.0])

        logging.info(
            "=== Round %d/%d (seed=%d, prefixes=%d, flaps=%d, hold=%.1fs) ===",
            round_idx + 1,
            args.num_rounds,
            round_seed,
            prefix_count,
            flaps,
            hold_down,
        )

        for idx, scenario in enumerate(order):
            sc_seed = round_seed + idx
            entry = inject_scenario(
                scenario=scenario,
                run_id=f"{args.run_id}_r{round_idx + 1}",
                seed=sc_seed,
                journal=journal,
                prefix_count=prefix_count,
                flaps=flaps,
                flap_interval_sec=flap_interval,
                hold_down_sec=hold_down,
                post_injection_quiet_sec=args.post_quiet_sec,
                restore_after=True,
                topology_graph_path=topo_graph,
                containers=containers,
                remote_link_neighbor=remote_nbr,
                remote_link_edge_id=remote_edge,
            )
            summary.append(
                {
                    "round": round_idx + 1,
                    "incident_id": entry.incident_id,
                    "label_class": entry.label_class,
                    "seed": entry.seed,
                }
            )
            time.sleep(args.cooldown_sec)

    for u_idx in range(args.include_e8_unknown):
        u_seed = args.base_seed + 900 + u_idx
        entry = inject_scenario(
            scenario="UNKNOWN",
            run_id=f"{args.run_id}_e8",
            seed=u_seed,
            journal=journal,
            prefix_count=6 + u_idx * 2,
            flaps=2,
            flap_interval_sec=0.8,
            hold_down_sec=2.5,
            post_injection_quiet_sec=args.post_quiet_sec,
            restore_after=True,
            topology_graph_path=topo_graph,
            containers=containers,
            remote_link_neighbor=remote_nbr,
            remote_link_edge_id=remote_edge,
        )
        summary.append(
            {
                "round": "E8",
                "incident_id": entry.incident_id,
                "label_class": entry.label_class,
                "seed": entry.seed,
            }
        )
        if u_idx < args.include_e8_unknown - 1:
            time.sleep(args.cooldown_sec)

    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "journal_path": str(journal_path),
                "total_incidents": len(summary),
                "incidents": summary,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
