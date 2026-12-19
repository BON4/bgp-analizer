#!/usr/bin/env python3
"""E1 / Phase B verification: cross-check normalized BMP stream against Ground Truth journal.

Verifies for every injected laboratory incident what BMP observations (Peer Down, Peer Up,
announcements, withdrawals, unique prefixes, MED/community/AS_PATH changes) occurred during
the incident window, without ever merging Ground Truth labels into feature records.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.io import load_normalized_records
from src.bgp.models import parse_utc_iso
from src.ingestion.ground_truth import GroundTruthJournal


def verify_run(
    normalized_path: Path | str,
    ground_truth_path: Path | str,
    pad_before_sec: float = 1.0,
    pad_after_sec: float = 2.0,
) -> dict[str, Any]:
    records = load_normalized_records(normalized_path)
    entries = GroundTruthJournal(ground_truth_path).read_all()

    report_items: list[dict[str, Any]] = []
    for entry in entries:
        t_start = parse_utc_iso(entry.injection_start_utc) - timedelta(seconds=pad_before_sec)
        t_end = parse_utc_iso(entry.injection_end_utc) + timedelta(seconds=pad_after_sec)

        matched = [r for r in records if t_start <= r.timestamp <= t_end]
        ann = [r for r in matched if r.record_type == "announcement"]
        wd = [r for r in matched if r.record_type == "withdrawal"]
        peer_down = [r for r in matched if r.record_type == "state" and r.peer_state == "down"]
        peer_up = [r for r in matched if r.record_type == "state" and r.peer_state == "up"]

        observed_prefixes = sorted({r.prefix for r in matched if r.prefix is not None})
        expected_set = set(entry.affected_prefixes)
        prefix_overlap = sorted(expected_set & set(observed_prefixes))

        observed_peers = sorted({r.peer_address for r in matched if r.peer_address is not None})
        meds = sorted({r.attributes["med"] for r in ann if "med" in r.attributes})
        communities = sorted(
            {c for r in ann for c in (r.attributes.get("communities") or [])}
        )
        as_paths_sample = sorted(
            {tuple(r.as_path) for r in ann if r.as_path is not None}
        )[:5]

        report_items.append(
            {
                "incident_id": entry.incident_id,
                "label_class": entry.label_class,
                "root_cause_node_id": entry.root_cause_node_id,
                "root_cause_edge_id": entry.root_cause_edge_id,
                "window_start_utc": entry.injection_start_utc,
                "window_end_utc": entry.injection_end_utc,
                "bmp_records_in_window": len(matched),
                "announcements": len(ann),
                "withdrawals": len(wd),
                "peer_down_events": len(peer_down),
                "peer_up_events": len(peer_up),
                "peer_down_reasons": [
                    {
                        "peer": r.peer_address,
                        "reason": r.attributes.get("peer_down_reason"),
                        "bgp_error_code": r.attributes.get("bgp_error_code"),
                        "bgp_error_subcode": r.attributes.get("bgp_error_subcode"),
                    }
                    for r in peer_down
                ],
                "expected_prefix_count": len(expected_set),
                "matched_expected_prefixes": len(prefix_overlap),
                "observed_unique_prefixes": len(observed_prefixes),
                "observed_peers": observed_peers,
                "observed_meds": meds,
                "observed_communities": communities,
                "sample_as_paths": [list(p) for p in as_paths_sample],
            }
        )

    return {
        "normalized_path": str(normalized_path),
        "ground_truth_path": str(ground_truth_path),
        "total_normalized_records": len(records),
        "total_incidents": len(entries),
        "incidents": report_items,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-check normalized BMP records against Ground Truth.")
    parser.add_argument("--normalized", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", help="Optional JSON path to save verification report.")
    args = parser.parse_args(argv)

    result = verify_run(args.normalized, args.ground_truth)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
