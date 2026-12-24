#!/usr/bin/env python3
"""Download historical RouteViews BGP UPDATE MRT (.bz2) archives with provenance tracking (E5)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.models import parse_utc_iso
from src.ingestion.routeviews import RouteViewsDownloader


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download RouteViews historical MRT UPDATE archives.")
    parser.add_argument("--collector", default="route-views.amsix", help="RouteViews collector (e.g. route-views.amsix, route-views2).")
    parser.add_argument("--start-utc", required=True, help="Start UTC ISO-8601 timestamp.")
    parser.add_argument("--end-utc", required=True, help="End UTC ISO-8601 timestamp.")
    parser.add_argument("--raw-dir", default="data/raw/routeviews")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--allow-large-download", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s")

    dl = RouteViewsDownloader(raw_dir=args.raw_dir, manifests_dir=args.manifests_dir)
    manifest, mpath = dl.download_range(
        collector=args.collector,
        start_time_utc=parse_utc_iso(args.start_utc),
        end_time_utc=parse_utc_iso(args.end_utc),
        allow_large_download=args.allow_large_download,
    )
    ok = sum(1 for f in manifest.files if f.status in ("downloaded", "reused_existing"))
    err = len(manifest.files) - ok
    print(
        json.dumps(
            {
                "collector": manifest.collector,
                "files_ready": ok,
                "files_failed": err,
                "total_bytes": sum(f.size_bytes for f in manifest.files),
                "manifest_path": str(mpath),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if ok > 0 and err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
