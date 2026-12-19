"""MRT -> NormalizedBGPRecord adapter.

Strictly enforces AGENTS.md and SPEC.md:
- Never converts MRT into synthetic BMP records (`source_type` is always `"mrt"`).
- Preserves unavailability: `peer_state` is `None` for MRT UPDATE records (absence of
  peer-down in MRT does NOT prove a BGP session stayed up).
- Withdrawals do not carry AS_PATH or NEXT_HOP, so those fields remain `None` (not `[]`/`""`).
- Validates prefixes and parses AS_PATH deterministically while logging data-quality issues.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Iterable, Optional

from src.bgp.models import (
    NormalizedBGPRecord,
    RawMRTElem,
    parse_as_path,
    validate_prefix,
)

logger = logging.getLogger(__name__)

_ELEM_TYPE_MAP: dict[str, str] = {
    "A": "announcement",
    "W": "withdrawal",
    "R": "rib",
    "S": "state",
}


@dataclass
class MRTNormalizationStats:
    """Data-quality counters accumulated during MRT normalization."""

    input_elems: int = 0
    output_records: int = 0
    announcements: int = 0
    withdrawals: int = 0
    rib_entries: int = 0
    state_records: int = 0
    unknown_record_types: int = 0
    invalid_prefix_count: int = 0
    malformed_as_path_count: int = 0
    as_set_count: int = 0
    missing_peer_asn_count: int = 0
    missing_peer_address_count: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_elems": self.input_elems,
            "output_records": self.output_records,
            "announcements": self.announcements,
            "withdrawals": self.withdrawals,
            "rib_entries": self.rib_entries,
            "state_records": self.state_records,
            "unknown_record_types": self.unknown_record_types,
            "invalid_prefix_count": self.invalid_prefix_count,
            "malformed_as_path_count": self.malformed_as_path_count,
            "as_set_count": self.as_set_count,
            "missing_peer_asn_count": self.missing_peer_asn_count,
            "missing_peer_address_count": self.missing_peer_address_count,
        }


def normalize_mrt_elem(
    elem: RawMRTElem,
    stats: Optional[MRTNormalizationStats] = None,
) -> NormalizedBGPRecord:
    """Convert one RawMRTElem into a NormalizedBGPRecord with `source_type='mrt'`."""
    if stats is not None:
        stats.input_elems += 1

    ts_utc = datetime.fromtimestamp(elem.timestamp_epoch, tz=timezone.utc)
    record_type = _ELEM_TYPE_MAP.get(elem.elem_type, "unknown")

    if stats is not None:
        if record_type == "announcement":
            stats.announcements += 1
        elif record_type == "withdrawal":
            stats.withdrawals += 1
        elif record_type == "rib":
            stats.rib_entries += 1
        elif record_type == "state":
            stats.state_records += 1
        else:
            stats.unknown_record_types += 1

    # Validate prefix without fabricating empty strings
    validated_prefix: Optional[str] = None
    if elem.prefix is not None:
        validated_prefix = validate_prefix(elem.prefix)
        if validated_prefix is None:
            if stats is not None:
                stats.invalid_prefix_count += 1
            logger.warning("Invalid prefix in MRT elem (%s): %r", elem.source_file, elem.prefix)

    # Parse AS_PATH (remains None for withdrawals or when unavailable)
    as_path: Optional[list[int]]
    has_as_set = False
    malformed_as_path = False
    if elem.as_path_raw is None:
        as_path = None
    else:
        as_path, has_as_set, malformed_as_path = parse_as_path(elem.as_path_raw)
        if has_as_set and stats is not None:
            stats.as_set_count += 1
        if malformed_as_path:
            if stats is not None:
                stats.malformed_as_path_count += 1
            logger.warning(
                "Malformed AS_PATH token in MRT elem (%s): %r", elem.source_file, elem.as_path_raw
            )

    if elem.peer_asn is None and stats is not None:
        stats.missing_peer_asn_count += 1
    if elem.peer_address is None and stats is not None:
        stats.missing_peer_address_count += 1

    # Build source_id preserving provenance
    source_filename = Path(elem.source_file).name if "/" in elem.source_file else elem.source_file
    project = elem.project or "unknown_project"
    collector = elem.collector or "unknown_collector"
    source_id = f"{project}:{collector}:{source_filename}"

    attributes: dict[str, Any] = {
        "bgpstream_elem_type": elem.elem_type,
        "project": elem.project,
    }
    if elem.as_path_raw is not None:
        attributes["as_path_raw"] = elem.as_path_raw
    if has_as_set:
        attributes["has_as_set"] = True
    if malformed_as_path:
        attributes["malformed_as_path"] = True
    if elem.communities is not None:
        attributes["communities"] = list(elem.communities)
    if elem.record_status is not None:
        attributes["record_status"] = elem.record_status
    if elem.prefix is not None and validated_prefix is None:
        attributes["invalid_prefix_raw"] = elem.prefix

    record = NormalizedBGPRecord(
        timestamp=ts_utc,
        source_type="mrt",
        source_id=source_id,
        collector_id=elem.collector,
        peer_asn=elem.peer_asn,
        peer_address=elem.peer_address,
        peer_state=elem.peer_state_raw if record_type == "state" else None,
        record_type=record_type,
        prefix=validated_prefix,
        as_path=as_path,
        next_hop=elem.next_hop,
        attributes=attributes,
    )

    if stats is not None:
        stats.output_records += 1
    return record


def normalize_mrt_stream(
    elems: Iterable[RawMRTElem],
    sort_deterministic: bool = True,
    stats: Optional[MRTNormalizationStats] = None,
) -> list[NormalizedBGPRecord]:
    """Normalize an iterable of RawMRTElem into a deterministic list of NormalizedBGPRecord."""
    records = [normalize_mrt_elem(e, stats=stats) for e in elems]
    if sort_deterministic:
        records.sort(key=lambda r: r.sort_key())
    return records
