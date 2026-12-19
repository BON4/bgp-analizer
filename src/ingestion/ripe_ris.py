"""RIPE RIS historical BGP UPDATE downloader with full provenance tracking.

Follows DATASETS.md and AGENTS.md:
- Never overwrites existing raw MRT files (reuses and verifies checksum instead).
- Guards against accidental bulk downloads unless explicitly enabled.
- Records source URL, download UTC timestamp, SHA-256 checksum, size, git commit,
  and environment versions in a JSON manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
from typing import Optional

import requests

from src.bgp.models import ensure_utc, format_utc_iso

logger = logging.getLogger(__name__)

RIPE_RIS_BASE_URL = "https://data.ris.ripe.net"
RIPE_RIS_SLOT_MINUTES = 5
DEFAULT_MAX_FILES_WITHOUT_OVERRIDE = 48  # 4 hours of 5-min files for safe pilot downloads


@dataclass(frozen=True)
class RipeRisFileSpec:
    """Descriptor for one 5-minute RIPE RIS updates archive file."""

    collector: str
    slot_start_utc: datetime
    slot_end_utc: datetime
    filename: str
    url: str


@dataclass(frozen=True)
class DownloadFileProvenance:
    """Provenance record for a single downloaded (or reused) raw MRT file."""

    collector: str
    slot_start_utc: str
    slot_end_utc: str
    filename: str
    url: str
    local_path: str
    sha256: str
    size_bytes: int
    status: str  # "downloaded", "reused_existing", "missing_remote", "error"
    http_status: Optional[int]
    last_modified: Optional[str]
    downloaded_at_utc: str
    error_message: Optional[str] = None


@dataclass(frozen=True)
class DownloadManifest:
    """Full provenance manifest for a RIPE RIS download run."""

    schema_version: str
    source_type: str
    project: str
    collector: str
    record_type: str
    requested_start_utc: str
    requested_end_utc: str
    created_at_utc: str
    git_commit: Optional[str]
    python_version: str
    platform: str
    files: list[DownloadFileProvenance]

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "source_type": self.source_type,
            "project": self.project,
            "collector": self.collector,
            "record_type": self.record_type,
            "requested_start_utc": self.requested_start_utc,
            "requested_end_utc": self.requested_end_utc,
            "created_at_utc": self.created_at_utc,
            "git_commit": self.git_commit,
            "python_version": self.python_version,
            "platform": self.platform,
            "files": [asdict(f) for f in self.files],
        }

    def save(self, manifest_path: Path | str) -> Path:
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path


def floor_to_5min_utc(dt: datetime) -> datetime:
    """Round a UTC timestamp down to the nearest 5-minute RIPE RIS file boundary."""
    utc_dt = ensure_utc(dt)
    floored_minute = (utc_dt.minute // RIPE_RIS_SLOT_MINUTES) * RIPE_RIS_SLOT_MINUTES
    return utc_dt.replace(minute=floored_minute, second=0, microsecond=0)


def build_ripe_ris_update_urls(
    collector: str,
    start_time_utc: datetime,
    end_time_utc: datetime,
    base_url: str = RIPE_RIS_BASE_URL,
) -> list[RipeRisFileSpec]:
    """Generate deterministic list of RIPE RIS 5-minute updates.YYYYMMDD.HHMM.gz URLs.

    The interval is half-open `[start_time_utc, end_time_utc)`. If `start_time_utc == end_time_utc`,
    returns the single 5-minute archive containing `start_time_utc`.
    """
    start = ensure_utc(start_time_utc)
    end = ensure_utc(end_time_utc)
    if end < start:
        raise ValueError(
            f"end_time_utc ({format_utc_iso(end)}) must be >= start_time_utc ({format_utc_iso(start)})"
        )
    collector_clean = collector.strip().lower()
    if not collector_clean:
        raise ValueError("collector must be a non-empty string (e.g. 'rrc00')")

    slot = floor_to_5min_utc(start)
    step = timedelta(minutes=RIPE_RIS_SLOT_MINUTES)
    specs: list[RipeRisFileSpec] = []

    while True:
        slot_end = slot + step
        ym = slot.strftime("%Y.%m")
        ymd = slot.strftime("%Y%m%d")
        hm = slot.strftime("%H%M")
        filename = f"updates.{ymd}.{hm}.gz"
        url = f"{base_url.rstrip('/')}/{collector_clean}/{ym}/{filename}"
        specs.append(
            RipeRisFileSpec(
                collector=collector_clean,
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


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit() -> Optional[str]:
    """Best-effort retrieval of the current git HEAD commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


class RipeRisDownloader:
    """Downloads historical RIPE RIS MRT UPDATE archives without overwriting existing raw files."""

    def __init__(
        self,
        raw_dir: Path | str = "data/raw/ripe_ris",
        manifests_dir: Path | str = "data/manifests",
        base_url: str = RIPE_RIS_BASE_URL,
        timeout_seconds: int = 60,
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
        max_files_guard: int = DEFAULT_MAX_FILES_WITHOUT_OVERRIDE,
        manifest_path: Optional[Path | str] = None,
    ) -> tuple[DownloadManifest, Path]:
        """Download all 5-minute RIPE RIS UPDATE files covering [start_time_utc, end_time_utc)."""
        start = ensure_utc(start_time_utc)
        end = ensure_utc(end_time_utc)
        specs = build_ripe_ris_update_urls(
            collector=collector,
            start_time_utc=start,
            end_time_utc=end,
            base_url=self.base_url,
        )

        if len(specs) > max_files_guard and not allow_large_download:
            raise ValueError(
                f"Refusing to download {len(specs)} RIPE RIS files (> {max_files_guard} pilot guard). "
                "Start with a smaller time window or pass allow_large_download=True explicitly."
            )

        provenance_list: list[DownloadFileProvenance] = []
        for spec in specs:
            prov = self._fetch_single_file(spec)
            provenance_list.append(prov)

        now_utc = datetime.now(timezone.utc)
        manifest = DownloadManifest(
            schema_version="1.0",
            source_type="mrt",
            project="ris",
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
            tag = (
                f"ripe_ris_{collector.strip().lower()}_"
                f"{start.strftime('%Y%m%dT%H%M%SZ')}_{end.strftime('%Y%m%dT%H%M%SZ')}.json"
            )
            target_manifest = self.manifests_dir / tag
        else:
            target_manifest = Path(manifest_path)

        saved_path = manifest.save(target_manifest)
        logger.info("Saved RIPE RIS provenance manifest to %s", saved_path)
        return manifest, saved_path

    def _fetch_single_file(self, spec: RipeRisFileSpec) -> DownloadFileProvenance:
        ym = spec.slot_start_utc.strftime("%Y.%m")
        target_path = self.raw_dir / spec.collector / ym / spec.filename
        target_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = format_utc_iso(datetime.now(timezone.utc))

        # Rule 9 (AGENTS.md): Never overwrite existing non-empty raw files.
        if target_path.exists() and target_path.stat().st_size > 0:
            sha = compute_sha256(target_path)
            size = target_path.stat().st_size
            logger.info("Reusing existing raw MRT file (not overwriting): %s (%d bytes)", target_path, size)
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

        logger.info("Downloading RIPE RIS archive: %s -> %s", spec.url, target_path)
        tmp_path = target_path.with_suffix(target_path.suffix + ".part")
        try:
            with self.session.get(spec.url, stream=True, timeout=self.timeout_seconds) as resp:
                if resp.status_code == 404:
                    logger.warning("Remote MRT archive not found (404): %s", spec.url)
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
