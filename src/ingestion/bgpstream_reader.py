"""MRT reader built on CAIDA BGPStream (`pybgpstream`).

Per ARCHITECTURE.md and DATASETS.md, Stage 1 uses CAIDA BGPStream rather than
implementing a custom binary MRT parser. Supports:
1. `singlefile` mode: deterministic reading of locally downloaded RIPE RIS/RouteViews MRT files.
2. `broker` mode: streaming directly via the CAIDA BGPStream broker.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import importlib.metadata
import logging
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from src.bgp.models import RawMRTElem, ensure_utc

logger = logging.getLogger(__name__)


class BGPStreamNotAvailableError(RuntimeError):
    """Raised when pybgpstream / libbgpstream is not installed in the active Python environment."""


def is_bgpstream_available() -> bool:
    """Return True if `pybgpstream` can be imported in this runtime."""
    try:
        import pybgpstream  # noqa: F401

        return True
    except ImportError:
        return False


def get_bgpstream_version() -> Optional[str]:
    """Return installed `pybgpstream` distribution version, or None if unavailable."""
    try:
        return importlib.metadata.version("pybgpstream")
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass
class MRTReadStats:
    """Counters for data-quality auditing during MRT extraction."""

    files_processed: int = 0
    total_elems_seen: int = 0
    elems_emitted: int = 0
    filtered_out_time_range: int = 0
    announcements: int = 0
    withdrawals: int = 0
    rib_entries: int = 0
    peer_state_messages: int = 0
    other_elem_types: int = 0
    malformed_elems: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "files_processed": self.files_processed,
            "total_elems_seen": self.total_elems_seen,
            "elems_emitted": self.elems_emitted,
            "filtered_out_time_range": self.filtered_out_time_range,
            "announcements": self.announcements,
            "withdrawals": self.withdrawals,
            "rib_entries": self.rib_entries,
            "peer_state_messages": self.peer_state_messages,
            "other_elem_types": self.other_elem_types,
            "malformed_elems": self.malformed_elems,
        }


class BGPStreamMRTReader:
    """Reads BGP UPDATE/RIB elements from MRT files via CAIDA BGPStream."""

    def __init__(self, bgpstream_module: Optional[Any] = None) -> None:
        if bgpstream_module is not None:
            self._bs = bgpstream_module
        else:
            try:
                import pybgpstream

                self._bs = pybgpstream
            except ImportError as exc:
                raise BGPStreamNotAvailableError(
                    "pybgpstream is not available in this Python environment. "
                    "Build/run via docker/bgpstream.Dockerfile or install libbgpstream + pybgpstream."
                ) from exc

    def read_local_files(
        self,
        mrt_files: Sequence[Path | str],
        collector: Optional[str] = None,
        project: str = "ris",
        start_time_utc: Optional[datetime] = None,
        end_time_utc: Optional[datetime] = None,
        max_records: Optional[int] = None,
        stats: Optional[MRTReadStats] = None,
    ) -> Iterator[RawMRTElem]:
        """Deterministically read one or more local MRT UPDATE files using BGPStream singlefile mode."""
        stats_obj = stats if stats is not None else MRTReadStats()
        start_epoch = ensure_utc(start_time_utc).timestamp() if start_time_utc else None
        end_epoch = ensure_utc(end_time_utc).timestamp() if end_time_utc else None

        sorted_paths = sorted(Path(p) for p in mrt_files)
        emitted = 0

        for file_path in sorted_paths:
            if not file_path.exists():
                raise FileNotFoundError(f"MRT file not found: {file_path}")

            logger.info("Reading MRT file via CAIDA BGPStream (singlefile): %s", file_path)
            stream = self._bs.BGPStream(data_interface="singlefile")
            stream.set_data_interface_option("singlefile", "upd-file", str(file_path))
            stats_obj.files_processed += 1

            for elem in stream:
                raw_elem = self._extract_elem(
                    elem=elem,
                    source_file=str(file_path),
                    default_collector=collector,
                    default_project=project,
                    stats=stats_obj,
                )
                if raw_elem is None:
                    continue
                if start_epoch is not None and raw_elem.timestamp_epoch < start_epoch:
                    stats_obj.filtered_out_time_range += 1
                    continue
                if end_epoch is not None and raw_elem.timestamp_epoch >= end_epoch:
                    stats_obj.filtered_out_time_range += 1
                    continue

                stats_obj.elems_emitted += 1
                emitted += 1
                yield raw_elem

                if max_records is not None and emitted >= max_records:
                    logger.info("Reached max_records=%d limit; stopping MRT extraction.", max_records)
                    return

    def read_broker(
        self,
        collector: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        project: str = "ris",
        record_type: str = "updates",
        max_records: Optional[int] = None,
        stats: Optional[MRTReadStats] = None,
    ) -> Iterator[RawMRTElem]:
        """Read BGP elements directly via the CAIDA BGPStream broker interface."""
        stats_obj = stats if stats is not None else MRTReadStats()
        start = ensure_utc(start_time_utc)
        end = ensure_utc(end_time_utc)
        if end <= start:
            raise ValueError("end_time_utc must be strictly greater than start_time_utc")

        stream = self._bs.BGPStream(
            from_time=start.strftime("%Y-%m-%d %H:%M:%S UTC"),
            until_time=end.strftime("%Y-%m-%d %H:%M:%S UTC"),
            collectors=[collector],
            record_type=record_type,
        )
        source_label = f"bgpstream_broker:{project}:{collector}:{record_type}"
        emitted = 0

        for elem in stream:
            raw_elem = self._extract_elem(
                elem=elem,
                source_file=source_label,
                default_collector=collector,
                default_project=project,
                stats=stats_obj,
            )
            if raw_elem is None:
                continue
            stats_obj.elems_emitted += 1
            emitted += 1
            yield raw_elem
            if max_records is not None and emitted >= max_records:
                return

    @staticmethod
    def _extract_elem(
        elem: Any,
        source_file: str,
        default_collector: Optional[str],
        default_project: Optional[str],
        stats: MRTReadStats,
    ) -> Optional[RawMRTElem]:
        stats.total_elems_seen += 1
        try:
            ts = float(elem.time)
        except (AttributeError, TypeError, ValueError) as exc:
            stats.malformed_elems += 1
            logger.warning("Skipping BGPStream elem with invalid timestamp in %s: %s", source_file, exc)
            return None

        elem_type = str(getattr(elem, "type", "") or "").strip()
        if elem_type == "A":
            stats.announcements += 1
        elif elem_type == "W":
            stats.withdrawals += 1
        elif elem_type == "R":
            stats.rib_entries += 1
        elif elem_type == "S":
            stats.peer_state_messages += 1
        else:
            stats.other_elem_types += 1

        fields = getattr(elem, "fields", None)
        if not isinstance(fields, dict):
            fields = {}

        raw_peer_asn = getattr(elem, "peer_asn", None)
        peer_asn: Optional[int]
        if raw_peer_asn is None or raw_peer_asn == "":
            peer_asn = None
        else:
            try:
                peer_asn = int(raw_peer_asn)
            except (TypeError, ValueError):
                peer_asn = None

        raw_peer_addr = getattr(elem, "peer_address", None)
        peer_address = str(raw_peer_addr).strip() if raw_peer_addr not in (None, "") else None

        collector_val = getattr(elem, "collector", None) or default_collector
        collector_str = str(collector_val).strip() if collector_val not in (None, "", "singlefile") else default_collector

        project_val = getattr(elem, "project", None) or default_project
        project_str = str(project_val).strip() if project_val not in (None, "", "singlefile") else default_project

        prefix_val = fields.get("prefix")
        prefix_str = str(prefix_val).strip() if prefix_val not in (None, "") else None

        as_path_val = fields.get("as-path")
        as_path_raw = str(as_path_val) if as_path_val is not None else None

        next_hop_val = fields.get("next-hop")
        next_hop_str = str(next_hop_val).strip() if next_hop_val not in (None, "") else None

        raw_comms = fields.get("communities")
        communities: Optional[list[str]]
        if raw_comms is None:
            communities = None
        elif isinstance(raw_comms, (list, set, tuple)):
            communities = sorted(str(c) for c in raw_comms)
        else:
            communities = [str(raw_comms)]

        peer_state_raw: Optional[str] = None
        if elem_type == "S":
            old_state = fields.get("old-state")
            new_state = fields.get("new-state")
            if new_state is not None:
                peer_state_raw = f"{old_state}->{new_state}" if old_state is not None else str(new_state)

        record_status = getattr(elem, "status", None)

        return RawMRTElem(
            timestamp_epoch=ts,
            collector=collector_str,
            project=project_str,
            source_file=source_file,
            elem_type=elem_type,
            peer_asn=peer_asn,
            peer_address=peer_address,
            prefix=prefix_str,
            as_path_raw=as_path_raw,
            next_hop=next_hop_str,
            communities=communities,
            peer_state_raw=peer_state_raw,
            record_status=str(record_status) if record_status is not None else None,
        )
