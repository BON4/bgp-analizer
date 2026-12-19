#!/usr/bin/env python3
"""Download historical RIPE RIS BGP UPDATE MRT archives with provenance tracking.

Usage example:
  python scripts/download/download_ripe_ris.py \
      --collector rrc00 \
      --start-utc 2024-01-15T00:00:00Z \
      --end-utc 2024-01-15T00:10:00Z \
      --raw-dir data/raw/ripe_ris
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional

import yaml

# Allow running directly as a script from repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.models import parse_utc_iso
from src.ingestion.ripe_ris import RipeRisDownloader


def _load_yaml(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download historical RIPE RIS BGP UPDATE MRT archives (no overwrite of raw files)."
    )
    parser.add_argument("--config", help="Optional YAML config file (e.g. configs/experiment.example.yaml).")
    parser.add_argument("--collector", help="RIPE RIS collector name (e.g. rrc00).")
    parser.add_argument("--start-utc", help="Start timestamp in UTC ISO-8601 (e.g. 2024-01-15T00:00:00Z).")
    parser.add_argument("--end-utc", help="End timestamp in UTC ISO-8601 (e.g. 2024-01-15T00:10:00Z).")
    parser.add_argument("--raw-dir", help="Target directory for raw MRT archives (default: data/raw/ripe_ris).")
    parser.add_argument(
        "--manifests-dir",
        help="Target directory for provenance manifests (default: data/manifests).",
    )
    parser.add_argument("--manifest-out", help="Explicit output path for the download manifest JSON.")
    parser.add_argument(
        "--allow-large-download",
        action="store_true",
        help="Explicitly allow downloading more than 48 five-minute files (>4 hours).",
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
    ing = cfg.get("ingestion", {})

    collector = args.collector or ing.get("collector")
    start_str = args.start_utc or ing.get("start_time_utc")
    end_str = args.end_utc or ing.get("end_time_utc")
    raw_dir = args.raw_dir or ing.get("raw_dir") or "data/raw/ripe_ris"
    manifests_dir = args.manifests_dir or ing.get("manifests_dir") or "data/manifests"

    if not collector or not start_str or not end_str:
        raise SystemExit(
            "Error: --collector, --start-utc, and --end-utc are required (via CLI flags or --config)."
        )

    start_utc = parse_utc_iso(start_str)
    end_utc = parse_utc_iso(end_str)

    downloader = RipeRisDownloader(raw_dir=raw_dir, manifests_dir=manifests_dir)
    manifest, manifest_path = downloader.download_range(
        collector=collector,
        start_time_utc=start_utc,
        end_time_utc=end_utc,
        allow_large_download=args.allow_large_download,
        manifest_path=args.manifest_out,
    )

    ok_count = sum(1 for f in manifest.files if f.status in ("downloaded", "reused_existing"))
    err_count = sum(1 for f in manifest.files if f.status not in ("downloaded", "reused_existing"))
    total_bytes = sum(f.size_bytes for f in manifest.files)

    summary = {
        "collector": manifest.collector,
        "requested_start_utc": manifest.requested_start_utc,
        "requested_end_utc": manifest.requested_end_utc,
        "files_total": len(manifest.files),
        "files_ready": ok_count,
        "files_failed_or_missing": err_count,
        "total_bytes": total_bytes,
        "manifest_path": str(manifest_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if ok_count > 0 and err_count == 0 else (0 if ok_count > 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
