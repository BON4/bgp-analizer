"""Data ingestion modules (RIPE RIS downloader and CAIDA BGPStream MRT reader)."""

from src.ingestion.bgpstream_reader import (
    BGPStreamNotAvailableError,
    BGPStreamMRTReader,
    MRTReadStats,
    get_bgpstream_version,
    is_bgpstream_available,
)
from src.ingestion.ripe_ris import (
    DownloadFileProvenance,
    DownloadManifest,
    RipeRisDownloader,
    build_ripe_ris_update_urls,
)

__all__ = [
    "BGPStreamMRTReader",
    "BGPStreamNotAvailableError",
    "DownloadFileProvenance",
    "DownloadManifest",
    "MRTReadStats",
    "RipeRisDownloader",
    "build_ripe_ris_update_urls",
    "get_bgpstream_version",
    "is_bgpstream_available",
]
