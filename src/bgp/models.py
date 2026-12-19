"""Core data models for BGP Event Intelligence Layer.

Aligned with SPEC.md (`NormalizedBGPRecord`) and AGENTS.md:
- All timestamps are strictly UTC.
- Missing/unavailable attributes are represented as None (`null`), NEVER `0` or `False`.
- `observed_fields` and `missing_fields` explicitly track field observability across
  BMP and MRT sources without conflating them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import re
from typing import Any, Optional

CANONICAL_OPTIONAL_FIELDS: tuple[str, ...] = (
    "collector_id",
    "peer_asn",
    "peer_address",
    "peer_state",
    "prefix",
    "as_path",
    "next_hop",
)

VALID_SOURCE_TYPES: frozenset[str] = frozenset({"mrt", "bmp"})
VALID_RECORD_TYPES: frozenset[str] = frozenset(
    {"announcement", "withdrawal", "rib", "state", "unknown"}
)

_AS_SET_RE = re.compile(r"\{[^}]*\}")


def ensure_utc(dt: datetime) -> datetime:
    """Validate and normalize a datetime to timezone-aware UTC.

    Raises ValueError for naive datetimes to prevent silent local-timezone bugs.
    """
    if not isinstance(dt, datetime):
        raise TypeError(f"Expected datetime, got {type(dt).__name__}")
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError(
            f"Naive datetime is not allowed; timestamps must be timezone-aware UTC: {dt!r}"
        )
    return dt.astimezone(timezone.utc)


def parse_utc_iso(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string (accepting trailing 'Z' or explicit offset)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid ISO-8601 timestamp string: {value!r}")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    return ensure_utc(dt)


def format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC string with trailing 'Z'."""
    utc_dt = ensure_utc(dt)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def validate_prefix(prefix: Optional[str]) -> Optional[str]:
    """Validate an IPv4 or IPv6 CIDR prefix and return its canonical string form.

    Returns None if prefix is None/empty or invalid.
    """
    if prefix is None:
        return None
    text = str(prefix).strip()
    if not text:
        return None
    try:
        net = ipaddress.ip_network(text, strict=False)
        return str(net)
    except ValueError:
        return None


def parse_as_path(as_path_raw: Optional[str]) -> tuple[Optional[list[int]], bool, bool]:
    """Parse a BGPStream/MRT AS_PATH string into a list of integer ASNs.

    Returns:
        (as_path, has_as_set, malformed)
        - If `as_path_raw` is None: returns (None, False, False) (field unavailable).
        - If `as_path_raw` is empty string `""`: returns ([], False, False) (observed empty AS_PATH).
        - Handles AS_SET tokens like `{64512,64513}` by extracting member ASNs in sorted order
          and setting `has_as_set=True` so callers know a set was encountered.
        - Handles 4-byte ASDOT notation (`high.low`) if encountered.
        - If any token cannot be parsed as a valid non-negative 32-bit ASN, sets `malformed=True`.
    """
    if as_path_raw is None:
        return None, False, False

    raw = str(as_path_raw).strip()
    if raw == "":
        return [], False, False

    has_as_set = bool(_AS_SET_RE.search(raw))
    malformed = False
    result: list[int] = []

    for token in raw.split():
        if token.startswith("{") and token.endswith("}"):
            has_as_set = True
            inner = token[1:-1].strip()
            if not inner:
                continue
            set_asns: list[int] = []
            for part in inner.split(","):
                asn = _parse_single_asn(part.strip())
                if asn is None:
                    malformed = True
                else:
                    set_asns.append(asn)
            result.extend(sorted(set_asns))
        else:
            asn = _parse_single_asn(token)
            if asn is None:
                malformed = True
            else:
                result.append(asn)

    return result, has_as_set, malformed


def _parse_single_asn(token: str) -> Optional[int]:
    if not token:
        return None
    if "." in token:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        try:
            high = int(parts[0])
            low = int(parts[1])
        except ValueError:
            return None
        if not (0 <= high <= 65535 and 0 <= low <= 65535):
            return None
        return (high << 16) + low
    try:
        val = int(token)
    except ValueError:
        return None
    if 0 <= val <= 4294967295:
        return val
    return None


@dataclass(frozen=True)
class RawMRTElem:
    """Raw element extracted from an MRT archive via CAIDA BGPStream."""

    timestamp_epoch: float
    collector: Optional[str]
    project: Optional[str]
    source_file: str
    elem_type: str
    peer_asn: Optional[int]
    peer_address: Optional[str]
    prefix: Optional[str]
    as_path_raw: Optional[str]
    next_hop: Optional[str]
    communities: Optional[list[str]] = None
    peer_state_raw: Optional[str] = None
    record_status: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizedBGPRecord:
    """Normalized BGP event record compatible with SPEC.md.

    Invariants:
    - `timestamp` is timezone-aware UTC.
    - `source_type` is `"mrt"` or `"bmp"`.
    - Absent optional fields are `None` (never `0` or `False`).
    - `observed_fields` lists all canonical fields present (non-None) on this record.
    - `missing_fields` lists canonical optional fields that are None on this record.
    """

    timestamp: datetime
    source_type: str
    source_id: str
    record_type: str
    collector_id: Optional[str] = None
    peer_asn: Optional[int] = None
    peer_address: Optional[str] = None
    peer_state: Optional[str] = None
    prefix: Optional[str] = None
    as_path: Optional[list[int]] = None
    next_hop: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    observed_fields: tuple[str, ...] = field(default_factory=tuple)
    missing_fields: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        utc_ts = ensure_utc(self.timestamp)
        object.__setattr__(self, "timestamp", utc_ts)

        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type={self.source_type!r}; expected one of {sorted(VALID_SOURCE_TYPES)}"
            )
        if not self.source_id:
            raise ValueError("source_id must be a non-empty string")
        if self.record_type not in VALID_RECORD_TYPES:
            raise ValueError(
                f"Invalid record_type={self.record_type!r}; expected one of {sorted(VALID_RECORD_TYPES)}"
            )

        if not self.observed_fields and not self.missing_fields:
            obs, miss = self._compute_field_availability()
            object.__setattr__(self, "observed_fields", obs)
            object.__setattr__(self, "missing_fields", miss)

    def _compute_field_availability(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        observed = ["timestamp", "source_type", "source_id", "record_type"]
        missing: list[str] = []
        for field_name in CANONICAL_OPTIONAL_FIELDS:
            if getattr(self, field_name) is not None:
                observed.append(field_name)
            else:
                missing.append(field_name)
        return tuple(sorted(observed)), tuple(sorted(missing))

    def sort_key(self) -> tuple[Any, ...]:
        """Deterministic canonical ordering key for reproducible processing."""
        as_path_key = tuple(self.as_path) if self.as_path is not None else ()
        return (
            self.timestamp,
            self.source_type,
            self.source_id,
            self.collector_id or "",
            self.peer_address or "",
            self.peer_asn if self.peer_asn is not None else -1,
            self.record_type,
            self.prefix or "",
            as_path_key,
            self.next_hop or "",
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary preserving None as null."""
        return {
            "timestamp": format_utc_iso(self.timestamp),
            "source_type": self.source_type,
            "source_id": self.source_id,
            "collector_id": self.collector_id,
            "peer_asn": self.peer_asn,
            "peer_address": self.peer_address,
            "peer_state": self.peer_state,
            "record_type": self.record_type,
            "prefix": self.prefix,
            "as_path": list(self.as_path) if self.as_path is not None else None,
            "next_hop": self.next_hop,
            "attributes": dict(self.attributes) if self.attributes else {},
            "observed_fields": list(self.observed_fields),
            "missing_fields": list(self.missing_fields),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizedBGPRecord":
        """Deserialize from a dictionary (e.g. JSONL line or Parquet row)."""
        raw_ts = data["timestamp"]
        if isinstance(raw_ts, datetime):
            ts = ensure_utc(raw_ts)
        else:
            ts = parse_utc_iso(str(raw_ts))

        raw_as_path = data.get("as_path")
        as_path: Optional[list[int]]
        if raw_as_path is None:
            as_path = None
        else:
            as_path = [int(x) for x in raw_as_path]

        raw_peer_asn = data.get("peer_asn")
        peer_asn = int(raw_peer_asn) if raw_peer_asn is not None else None

        raw_obs = data.get("observed_fields")
        raw_miss = data.get("missing_fields")

        return cls(
            timestamp=ts,
            source_type=str(data["source_type"]),
            source_id=str(data["source_id"]),
            collector_id=data.get("collector_id"),
            peer_asn=peer_asn,
            peer_address=data.get("peer_address"),
            peer_state=data.get("peer_state"),
            record_type=str(data["record_type"]),
            prefix=data.get("prefix"),
            as_path=as_path,
            next_hop=data.get("next_hop"),
            attributes=dict(data.get("attributes") or {}),
            observed_fields=tuple(raw_obs) if raw_obs is not None else (),
            missing_fields=tuple(raw_miss) if raw_miss is not None else (),
        )


@dataclass(frozen=True)
class CorrelatedEvent:
    """Logical BGP event emitted by EventCorrelator (without causal classification).

    Per AGENTS.md rule 1, correlation detects/groups events and does NOT assign a causal class.
    """

    event_id: str
    window_type: str
    window_size_seconds: Optional[float]
    step_seconds: Optional[float]
    grouping_key: str
    group_value: str
    window_start_utc: datetime
    window_end_utc: datetime
    first_record_utc: datetime
    last_record_utc: datetime
    open_reason: str
    close_reason: str
    update_count: int
    announcement_count: int
    withdrawal_count: int
    other_record_count: int
    withdrawal_announcement_ratio: Optional[float]
    unique_prefix_count: int
    unique_peer_count: int
    source_types: tuple[str, ...]
    source_ids: tuple[str, ...]
    collectors: tuple[str, ...]
    idle_timeout_seconds: Optional[float] = None
    aggregation_wait_seconds: float = 0.0
    peer_state_event_count: int = 0
    peer_down_count: int = 0
    peer_up_count: int = 0
    data_quality: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "window_type": self.window_type,
            "window_size_seconds": self.window_size_seconds,
            "step_seconds": self.step_seconds,
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "grouping_key": self.grouping_key,
            "group_value": self.group_value,
            "window_start_utc": format_utc_iso(self.window_start_utc),
            "window_end_utc": format_utc_iso(self.window_end_utc),
            "first_record_utc": format_utc_iso(self.first_record_utc),
            "last_record_utc": format_utc_iso(self.last_record_utc),
            "open_reason": self.open_reason,
            "close_reason": self.close_reason,
            "aggregation_wait_seconds": self.aggregation_wait_seconds,
            "update_count": self.update_count,
            "announcement_count": self.announcement_count,
            "withdrawal_count": self.withdrawal_count,
            "other_record_count": self.other_record_count,
            "peer_state_event_count": self.peer_state_event_count,
            "peer_down_count": self.peer_down_count,
            "peer_up_count": self.peer_up_count,
            "withdrawal_announcement_ratio": self.withdrawal_announcement_ratio,
            "unique_prefix_count": self.unique_prefix_count,
            "unique_peer_count": self.unique_peer_count,
            "source_types": list(self.source_types),
            "source_ids": list(self.source_ids),
            "collectors": list(self.collectors),
            "data_quality": dict(self.data_quality),
        }
