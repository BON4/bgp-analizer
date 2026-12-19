"""Unit tests for RIPE RIS URL generation, pilot guard, and no-overwrite raw behavior."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from src.ingestion.ripe_ris import (
    RipeRisDownloader,
    build_ripe_ris_update_urls,
    compute_sha256,
)


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        yield self._body


class _FakeSession:
    def __init__(self, responses: dict[str, _FakeResponse]) -> None:
        self._responses = responses
        self.requested_urls: list[str] = []

    def get(self, url: str, stream: bool = True, timeout: int = 60) -> _FakeResponse:
        self.requested_urls.append(url)
        return self._responses[url]


def test_build_ripe_ris_update_urls_5min_boundaries() -> None:
    start = datetime(2024, 1, 31, 23, 52, 0, tzinfo=timezone.utc)
    end = datetime(2024, 2, 1, 0, 5, 0, tzinfo=timezone.utc)
    specs = build_ripe_ris_update_urls("RRC00", start, end)
    assert [s.filename for s in specs] == [
        "updates.20240131.2350.gz",
        "updates.20240131.2355.gz",
        "updates.20240201.0000.gz",
    ]
    assert specs[0].url == "https://data.ris.ripe.net/rrc00/2024.01/updates.20240131.2350.gz"
    assert specs[2].url == "https://data.ris.ripe.net/rrc00/2024.02/updates.20240201.0000.gz"


def test_downloader_pilot_guard_refuses_large_range(tmp_path: Path) -> None:
    downloader = RipeRisDownloader(raw_dir=tmp_path / "raw", manifests_dir=tmp_path / "manifests")
    start = datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2024, 1, 16, 0, 0, 0, tzinfo=timezone.utc)  # 288 files > 48 default guard
    with pytest.raises(ValueError, match="pilot guard"):
        downloader.download_range("rrc00", start, end)


def test_downloader_never_overwrites_existing_raw_and_writes_manifest(tmp_path: Path) -> None:
    start = datetime(2024, 1, 15, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2024, 1, 15, 0, 10, 0, tzinfo=timezone.utc)

    raw_dir = tmp_path / "raw"
    manifests_dir = tmp_path / "manifests"

    # Pre-create first file to ensure it is NOT overwritten (AGENTS.md rule 9)
    existing_file = raw_dir / "rrc00" / "2024.01" / "updates.20240115.0000.gz"
    existing_file.parent.mkdir(parents=True, exist_ok=True)
    existing_bytes = b"ORIGINAL_RAW_DATA_DO_NOT_OVERWRITE"
    existing_file.write_bytes(existing_bytes)

    url_second = "https://data.ris.ripe.net/rrc00/2024.01/updates.20240115.0005.gz"
    second_bytes = b"SECOND_ARCHIVE_PAYLOAD"
    session = _FakeSession(
        {url_second: _FakeResponse(200, second_bytes, headers={"Last-Modified": "Mon, 15 Jan 2024 00:10:00 GMT"})}
    )

    downloader = RipeRisDownloader(raw_dir=raw_dir, manifests_dir=manifests_dir, session=session)
    manifest, manifest_path = downloader.download_range("rrc00", start, end)

    assert len(session.requested_urls) == 1
    assert session.requested_urls[0] == url_second
    assert existing_file.read_bytes() == existing_bytes

    assert manifest.files[0].status == "reused_existing"
    assert manifest.files[0].sha256 == compute_sha256(existing_file)
    assert manifest.files[1].status == "downloaded"
    assert manifest.files[1].size_bytes == len(second_bytes)

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["collector"] == "rrc00"
    assert len(saved["files"]) == 2
