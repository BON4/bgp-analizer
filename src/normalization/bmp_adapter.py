"""BMP -> NormalizedBGPRecord adapter (source_type='bmp').

Converts JSONL events produced by the Go RFC 7854 BMP collector (`cmd/bmp-collector`)
into canonical `NormalizedBGPRecord` instances without ever conflating BMP and MRT
observability.

Key guarantees (AGENTS.md & SPEC.md):
- `source_type` is always `"bmp"`.
- `peer_state` is populated (`"up"` / `"down"`) on BMP Peer Up / Peer Down notifications,
  and remains `None` on route monitoring records (never fabricated as `false` or `0`).
- Withdrawals keep `as_path=None` and `next_hop=None`.
- Supports filtering `policy_view` (`"pre_policy"`, `"post_policy"`, or `"both"`) so
  dual pre/post-policy BMP feeds from FRR do not silently double-count updates.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from src.bgp.models import (
    NormalizedBGPRecord,
    parse_utc_iso,
    validate_prefix,
)

logger = logging.getLogger(__name__)

VALID_POLICY_VIEWS: frozenset[str] = frozenset({"pre_policy", "post_policy", "both"})
VALID_TIMESTAMP_MODES: frozenset[str] = frozenset({"collector_receive", "bmp_header"})


@dataclass
class BMPNormalizationStats:
    """Data-quality and balance counters for BMP -> NormalizedBGPRecord adaptation."""

    input_events: int = 0
    output_records: int = 0
    announcements: int = 0
    withdrawals: int = 0
    peer_up_records: int = 0
    peer_down_records: int = 0
    skipped_control_events: int = 0
    skipped_policy_view_events: int = 0
    invalid_prefix_count: int = 0
    malformed_events: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_events": self.input_events,
            "output_records": self.output_records,
            "announcements": self.announcements,
            "withdrawals": self.withdrawals,
            "peer_up_records": self.peer_up_records,
            "peer_down_records": self.peer_down_records,
            "skipped_control_events": self.skipped_control_events,
            "skipped_policy_view_events": self.skipped_policy_view_events,
            "invalid_prefix_count": self.invalid_prefix_count,
            "malformed_events": self.malformed_events,
        }


def read_decoded_bmp_jsonl(input_path: Path | str) -> Iterator[dict[str, Any]]:
    """Stream raw decoded JSON objects produced by `cmd/bmp-collector`."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid decoded BMP JSON at {path}:{line_no}: {exc}") from exc


def normalize_bmp_event(
    event: dict[str, Any],
    source_id_prefix: str = "frr_bmp",
    policy_view: str = "pre_policy",
    timestamp_mode: str = "collector_receive",
    include_control_events: bool = False,
    stats: Optional[BMPNormalizationStats] = None,
) -> Optional[NormalizedBGPRecord]:
    """Normalize one decoded BMP JSON event into a NormalizedBGPRecord (or None if filtered).

    Note on `timestamp_mode`:
    FRRouting 10.2.x populates BMP Per-Peer Header timestamps with initial route/peer
    uptime rather than update emission time for re-advertised routes (discovered during E1).
    Therefore `collector_receive` (default) uses the collector's UTC receive timestamp while
    preserving the raw BMP header timestamp in `attributes["bmp_header_timestamp_utc"]`.
    """
    if policy_view not in VALID_POLICY_VIEWS:
        raise ValueError(f"Invalid policy_view={policy_view!r}; expected one of {sorted(VALID_POLICY_VIEWS)}")
    if timestamp_mode not in VALID_TIMESTAMP_MODES:
        raise ValueError(
            f"Invalid timestamp_mode={timestamp_mode!r}; expected one of {sorted(VALID_TIMESTAMP_MODES)}"
        )

    if stats is not None:
        stats.input_events += 1

    try:
        if timestamp_mode == "collector_receive" and event.get("received_at_utc"):
            ts_utc = parse_utc_iso(str(event["received_at_utc"]))
        else:
            ts_utc = parse_utc_iso(str(event["timestamp_utc"]))
    except (KeyError, ValueError, TypeError) as exc:
        if stats is not None:
            stats.malformed_events += 1
        logger.warning("Skipping BMP event with invalid timestamp: %s", exc)
        return None

    event_kind = str(event.get("event_kind") or "").strip().lower()
    post_policy = event.get("post_policy")

    # Route monitoring records can be duplicated if FRR exports both pre-policy and post-policy
    if event_kind in ("announcement", "withdrawal"):
        if policy_view == "pre_policy" and post_policy is True:
            if stats is not None:
                stats.skipped_policy_view_events += 1
            return None
        if policy_view == "post_policy" and post_policy is False:
            if stats is not None:
                stats.skipped_policy_view_events += 1
            return None

    record_type: str
    peer_state: Optional[str] = None
    if event_kind == "announcement":
        record_type = "announcement"
    elif event_kind == "withdrawal":
        record_type = "withdrawal"
    elif event_kind == "peer_up":
        record_type = "state"
        peer_state = "up"
    elif event_kind == "peer_down":
        record_type = "state"
        peer_state = "down"
    elif event_kind in ("initiation", "termination", "end_of_rib", "stats_report"):
        if not include_control_events:
            if stats is not None:
                stats.skipped_control_events += 1
            return None
        record_type = "state"
    else:
        if not include_control_events:
            if stats is not None:
                stats.skipped_control_events += 1
            return None
        record_type = "unknown"

    router_name = event.get("router_name")
    router_addr = str(event.get("router_address") or "unknown_router")
    collector_id = str(router_name) if router_name else router_addr
    source_id = f"{source_id_prefix}:{collector_id}"

    raw_peer_asn = event.get("peer_asn")
    peer_asn = int(raw_peer_asn) if raw_peer_asn is not None else None
    raw_peer_addr = event.get("peer_address")
    peer_address = str(raw_peer_addr) if raw_peer_addr not in (None, "") else None

    raw_prefix = event.get("prefix")
    validated_prefix: Optional[str] = None
    if raw_prefix is not None:
        validated_prefix = validate_prefix(str(raw_prefix))
        if validated_prefix is None:
            if stats is not None:
                stats.invalid_prefix_count += 1
            logger.warning("Invalid prefix in BMP event: %r", raw_prefix)

    raw_as_path = event.get("as_path")
    as_path: Optional[list[int]]
    if raw_as_path is None:
        as_path = None
    else:
        as_path = [int(a) for a in raw_as_path]

    raw_next_hop = event.get("next_hop")
    next_hop = str(raw_next_hop) if raw_next_hop not in (None, "") else None

    attrs: dict[str, Any] = {
        "bmp_message_type": event.get("bmp_message_type"),
        "bmp_event_kind": event_kind,
        "router_address": router_addr,
        "timestamp_mode": timestamp_mode,
        "timestamp_source": event.get("timestamp_source"),
        "bmp_header_timestamp_utc": event.get("timestamp_utc"),
        "received_at_utc": event.get("received_at_utc"),
    }
    if post_policy is not None:
        attrs["post_policy"] = bool(post_policy)
    if event.get("peer_bgp_id") is not None:
        attrs["peer_bgp_id"] = event["peer_bgp_id"]
    if event.get("local_pref") is not None:
        attrs["local_pref"] = int(event["local_pref"])
    if event.get("med") is not None:
        attrs["med"] = int(event["med"])
    if event.get("origin") is not None:
        attrs["origin"] = str(event["origin"])
    if event.get("communities"):
        attrs["communities"] = list(event["communities"])
    if event.get("as_path_raw") is not None:
        attrs["as_path_raw"] = str(event["as_path_raw"])
    if event.get("has_as_set"):
        attrs["has_as_set"] = True
    if event.get("peer_down_reason") is not None:
        attrs["peer_down_reason"] = int(event["peer_down_reason"])
    if event.get("bgp_error_code") is not None:
        attrs["bgp_error_code"] = int(event["bgp_error_code"])
    if event.get("bgp_error_subcode") is not None:
        attrs["bgp_error_subcode"] = int(event["bgp_error_subcode"])
    if isinstance(event.get("attributes"), dict):
        for k, v in event["attributes"].items():
            attrs.setdefault(k, v)

    record = NormalizedBGPRecord(
        timestamp=ts_utc,
        source_type="bmp",
        source_id=source_id,
        collector_id=collector_id,
        peer_asn=peer_asn,
        peer_address=peer_address,
        peer_state=peer_state,
        record_type=record_type,
        prefix=validated_prefix,
        as_path=as_path,
        next_hop=next_hop,
        attributes=attrs,
    )

    if stats is not None:
        stats.output_records += 1
        if event_kind == "announcement":
            stats.announcements += 1
        elif event_kind == "withdrawal":
            stats.withdrawals += 1
        elif event_kind == "peer_up":
            stats.peer_up_records += 1
        elif event_kind == "peer_down":
            stats.peer_down_records += 1

    return record


def normalize_bmp_stream(
    events: Iterable[dict[str, Any]],
    source_id_prefix: str = "frr_bmp",
    policy_view: str = "pre_policy",
    timestamp_mode: str = "collector_receive",
    include_control_events: bool = False,
    sort_deterministic: bool = True,
    stats: Optional[BMPNormalizationStats] = None,
) -> list[NormalizedBGPRecord]:
    """Normalize a stream of decoded BMP JSON events into a deterministic NormalizedBGPRecord list."""
    records: list[NormalizedBGPRecord] = []
    for ev in events:
        rec = normalize_bmp_event(
            ev,
            source_id_prefix=source_id_prefix,
            policy_view=policy_view,
            timestamp_mode=timestamp_mode,
            include_control_events=include_control_events,
            stats=stats,
        )
        if rec is not None:
            records.append(rec)
    if sort_deterministic:
        records.sort(key=lambda r: r.sort_key())
    return records
