"""RouteViews historical BGP UPDATE downloader with full provenance tracking (Experiment E5).

Follows DATASETS.md and AGENTS.md:
- Never overwrites existing raw MRT files (reuses and verifies SHA-256 instead).
- Guards against accidental bulk downloads unless explicitly enabled.
- Supports standard RouteViews 15-minute `updates.YYYYMMDD.HHMM.bz2` archives.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import logging
from pathlib import Path
import platform
import sys
from typing import Optional

import requests

from src.bgp.models import ensure_utc, format_utc_iso
from src.ingestion.ripe_ris import (
    DownloadFileProvenance,
    DownloadManifest,
    RipeRisFileSpec,
    compute_sha256,
    get_git_commit,
)

logger = logging.getLogger(__name__)

ROUTEVIEWS_BASE_URL = "https://archive.routeviews.org"
ROUTEVIEWS_SLOT_MINUTES = 15
DEFAULT_MAX_RV_FILES = 16  # 4 hours of 15-min files for safe pilot downloads


def floor_to_15min_utc(dt: datetime) -> datetime:
    utc_dt = ensure_utc(dt)
    floored_min = (utc_dt.minute // ROUTEVIEWS_SLOT_MINUTES) * ROUTEVIEWS_SLOT_MINUTES
    return utc_dt.replace(minute=floored_min, second=0, microsecond=0)


def build_routeviews_update_urls(
    collector: str,
    start_time_utc: datetime,
    end_time_utc: datetime,
    base_url: str = ROUTEVIEWS_BASE_URL,
) -> list[RipeRisFileSpec]:
    """Generate deterministic RouteViews 15-minute updates.YYYYMMDD.HHMM.bz2 URLs."""
    start = ensure_utc(start_time_utc)
    end = ensure_utc(end_time_utc)
    if end < start:
        raise ValueError("end_time_utc must be >= start_time_utc")
    coll = collector.strip().lower()
    if not coll:
        raise ValueError("collector must be a non-empty string (e.g. 'route-views2', 'route-views.amsix')")

    slot = floor_to_15min_utc(start)
    step = timedelta(minutes=ROUTEVIEWS_SLOT_MINUTES)
    specs: list[RipeRisFileSpec] = []

    while True:
        slot_end = slot + step
        ym = slot.strftime("%Y.%m")
        ymd = slot.strftime("%Y%m%d")
        hm = slot.strftime("%H%M")
        filename = f"updates.{ymd}.{hm}.bz2"
        if coll == "route-views2":
            url = f"{base_url.rstrip('/')}/bgpdata/{ym}/UPDATES/{filename}"
        else:
            url = f"{base_url.rstrip('/')}/{coll}/bgpdata/{ym}/UPDATES/{filename}"
        specs.append(
            RipeRisFileSpec(
                collector=coll,
                slot_start_utc=slot,
                slot_end_utc=slot_end,
                filename=filename,
                url=url,
            )
        )
        slot = slot_end
        if slot >= end:
            break

    return specs


class RouteViewsDownloader:
    """Downloads historical RouteViews MRT UPDATE (.bz2) archives with SHA-256 provenance."""

    def __init__(
        self,
        raw_dir: Path | str = "data/raw/routeviews",
        manifests_dir: Path | str = "data/manifests",
        base_url: str = ROUTEVIEWS_BASE_URL,
        timeout_seconds: int = 90,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.manifests_dir = Path(manifests_dir)
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()

    def download_range(
        self,
        collector: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        allow_large_download: bool = False,
        max_files_guard: int = DEFAULT_MAX_RV_FILES,
        manifest_path: Optional[Path | str] = None,
    ) -> tuple[DownloadManifest, Path]:
        start = ensure_utc(start_time_utc)
        end = ensure_utc(end_time_utc)
        specs = build_routeviews_update_urls(collector, start, end, base_url=self.base_url)

        if len(specs) > max_files_guard and not allow_large_download:
            raise ValueError(
                f"Refusing to download {len(specs)} RouteViews files (> {max_files_guard} pilot guard). "
                "Use a smaller range or pass allow_large_download=True."
            )

        provenance_list = [self._fetch_single_file(spec) for spec in specs]
        now_utc = datetime.now(timezone.utc)
        manifest = DownloadManifest(
            schema_version="1.0",
            source_type="mrt",
            project="routeviews",
            collector=collector.strip().lower(),
            record_type="updates",
            requested_start_utc=format_utc_iso(start),
            requested_end_utc=format_utc_iso(end),
            created_at_utc=format_utc_iso(now_utc),
            git_commit=get_git_commit(),
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            files=provenance_list,
        )
        if manifest_path is None:
            safe_coll = collector.strip().lower().replace(".", "_")
            tag = f"routeviews_{safe_coll}_{start.strftime('%Y%m%dT%H%M%SZ')}_{end.strftime('%Y%m%dT%H%M%SZ')}.json"
            target_manifest = self.manifests_dir / tag
        else:
            target_manifest = Path(manifest_path)

        saved_path = manifest.save(target_manifest)
        return manifest, saved_path

    def _fetch_single_file(self, spec: RipeRisFileSpec) -> DownloadFileProvenance:
        ym = spec.slot_start_utc.strftime("%Y.%m")
        target_path = self.raw_dir / spec.collector / ym / spec.filename
        target_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = format_utc_iso(datetime.now(timezone.utc))

        if target_path.exists() and target_path.stat().st_size > 0:
            sha = compute_sha256(target_path)
            size = target_path.stat().st_size
            logger.info("Reusing existing raw RouteViews file: %s (%d bytes)", target_path, size)
            return DownloadFileProvenance(
                collector=spec.collector,
                slot_start_utc=format_utc_iso(spec.slot_start_utc),
                slot_end_utc=format_utc_iso(spec.slot_end_utc),
                filename=spec.filename,
                url=spec.url,
                local_path=str(target_path),
                sha256=sha,
                size_bytes=size,
                status="reused_existing",
                http_status=None,
                last_modified=None,
                downloaded_at_utc=now_iso,
            )

        logger.info("Downloading RouteViews archive: %s -> %s", spec.url, target_path)
        tmp_path = target_path.with_suffix(target_path.suffix + ".part")
        try:
            with self.session.get(spec.url, stream=True, timeout=self.timeout_seconds) as resp:
                if resp.status_code == 404:
                    return DownloadFileProvenance(
                        collector=spec.collector,
                        slot_start_utc=format_utc_iso(spec.slot_start_utc),
                        slot_end_utc=format_utc_iso(spec.slot_end_utc),
                        filename=spec.filename,
                        url=spec.url,
                        local_path=str(target_path),
                        sha256="",
                        size_bytes=0,
                        status="missing_remote",
                        http_status=404,
                        last_modified=resp.headers.get("Last-Modified"),
                        downloaded_at_utc=now_iso,
                        error_message="HTTP 404 Not Found",
                    )
                resp.raise_for_status()
                hasher = hashlib.sha256()
                size = 0
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
                            hasher.update(chunk)
                            size += len(chunk)
                tmp_path.replace(target_path)
                return DownloadFileProvenance(
                    collector=spec.collector,
                    slot_start_utc=format_utc_iso(spec.slot_start_utc),
                    slot_end_utc=format_utc_iso(spec.slot_end_utc),
                    filename=spec.filename,
                    url=spec.url,
                    local_path=str(target_path),
                    sha256=hasher.hexdigest(),
                    size_bytes=size,
                    status="downloaded",
                    http_status=resp.status_code,
                    last_modified=resp.headers.get("Last-Modified"),
                    downloaded_at_utc=now_iso,
                )
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            logger.error("Failed to download %s: %s", spec.url, exc)
            return DownloadFileProvenance(
                collector=spec.collector,
                slot_start_utc=format_utc_iso(spec.slot_start_utc),
                slot_end_utc=format_utc_iso(spec.slot_end_utc),
                filename=spec.filename,
                url=spec.url,
                local_path=str(target_path),
                sha256="",
                size_bytes=0,
                status="error",
                http_status=None,
                last_modified=None,
                downloaded_at_utc=now_iso,
                error_message=str(exc),
            )
