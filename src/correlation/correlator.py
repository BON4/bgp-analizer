"""Event Correlator (Phase C: Fixed, Sliding, Idle-Time, and Hybrid Windows).

Follows SPEC.md, ARCHITECTURE.md, and AGENTS.md:
- Separates correlation/event detection from causal classification (emits NO causal labels).
- Supports all four windowing algorithms:
  1. `fixed`: tumbling non-overlapping `[k*W, (k+1)*W)` windows.
  2. `sliding`: overlapping `[k*S, k*S + W)` windows with `0 < S <= W`.
  3. `idle_time`: session-style window opened on first record of a group and closed after
     inactivity exceeding `idle_timeout_seconds` (`τ_idle`) or stream EOF.
  4. `hybrid`: opened on first record of a group and closed on whichever happens first:
     inactivity `> τ_idle` OR elapsed window duration `>= window_size_seconds` (`Δt_max`)
     OR stream EOF.
- Supports grouping by `peer` (default), `global`, `collector`, or `combined` (`collector|peer`).
- Handles out-of-order arrivals deterministically (canonical UTC sort + out-of-order counter).
- Computes honest `aggregation_wait_seconds` (from first record to window close time).
- Preserves BMP `peer_state` (`up`/`down`) events in windows when `include_peer_state_records=True`
  while retaining backward-compatible filtering via `include_peer_state_records=False`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import math
from typing import Iterable, Optional, Sequence

from src.bgp.models import CorrelatedEvent, NormalizedBGPRecord, format_utc_iso
from src.features.basic import safe_ratio

VALID_WINDOW_TYPES: frozenset[str] = frozenset({"fixed", "sliding", "idle_time", "hybrid"})
VALID_GROUPING_KEYS: frozenset[str] = frozenset({"peer", "global", "collector", "combined"})


@dataclass(frozen=True)
class CorrelatorConfig:
    """Configuration for EventCorrelator (fixed, sliding, idle_time, hybrid)."""

    window_type: str = "fixed"
    window_size_seconds: Optional[float] = 10.0
    step_seconds: Optional[float] = None
    idle_timeout_seconds: Optional[float] = None
    grouping_key: str = "peer"
    min_updates: int = 1
    include_non_update_records: bool = False
    include_peer_state_records: bool = False
    retain_member_records: bool = False

    def __post_init__(self) -> None:
        if self.window_type not in VALID_WINDOW_TYPES:
            raise ValueError(
                f"Unsupported window_type={self.window_type!r}; "
                f"expected one of {sorted(VALID_WINDOW_TYPES)}"
            )

        if self.window_type == "fixed":
            if self.window_size_seconds is None or self.window_size_seconds <= 0:
                raise ValueError("window_size_seconds must be > 0 for fixed windows")
            effective_step = (
                float(self.window_size_seconds)
                if self.step_seconds is None
                else float(self.step_seconds)
            )
            if not math.isclose(effective_step, float(self.window_size_seconds)):
                raise ValueError(
                    "For fixed windows, step_seconds must be omitted or equal to window_size_seconds"
                )
            object.__setattr__(self, "window_size_seconds", float(self.window_size_seconds))
            object.__setattr__(self, "step_seconds", effective_step)
            object.__setattr__(self, "idle_timeout_seconds", None)

        elif self.window_type == "sliding":
            if self.window_size_seconds is None or self.window_size_seconds <= 0:
                raise ValueError("window_size_seconds must be > 0 for sliding windows")
            effective_step = (
                float(self.window_size_seconds)
                if self.step_seconds is None
                else float(self.step_seconds)
            )
            if effective_step <= 0:
                raise ValueError("step_seconds must be > 0 for sliding windows")
            if effective_step > float(self.window_size_seconds):
                raise ValueError("step_seconds must be <= window_size_seconds for sliding windows")
            object.__setattr__(self, "window_size_seconds", float(self.window_size_seconds))
            object.__setattr__(self, "step_seconds", effective_step)
            object.__setattr__(self, "idle_timeout_seconds", None)

        elif self.window_type == "idle_time":
            if self.idle_timeout_seconds is None or self.idle_timeout_seconds <= 0:
                raise ValueError("idle_timeout_seconds (τ_idle) must be > 0 for idle_time windows")
            object.__setattr__(self, "idle_timeout_seconds", float(self.idle_timeout_seconds))
            object.__setattr__(self, "window_size_seconds", None)
            object.__setattr__(self, "step_seconds", None)

        elif self.window_type == "hybrid":
            if self.idle_timeout_seconds is None or self.idle_timeout_seconds <= 0:
                raise ValueError("idle_timeout_seconds (τ_idle) must be > 0 for hybrid windows")
            if self.window_size_seconds is None or self.window_size_seconds <= 0:
                raise ValueError(
                    "window_size_seconds (max window duration Δt_max) must be > 0 for hybrid windows"
                )
            object.__setattr__(self, "idle_timeout_seconds", float(self.idle_timeout_seconds))
            object.__setattr__(self, "window_size_seconds", float(self.window_size_seconds))
            object.__setattr__(self, "step_seconds", None)

        if self.grouping_key not in VALID_GROUPING_KEYS:
            raise ValueError(
                f"Invalid grouping_key={self.grouping_key!r}; expected one of {sorted(VALID_GROUPING_KEYS)}"
            )
        if self.min_updates < 1:
            raise ValueError("min_updates must be >= 1")


@dataclass
class CorrelatorStats:
    """Execution and data-quality diagnostics for EventCorrelator."""

    input_records: int = 0
    correlated_records: int = 0
    skipped_non_update_records: int = 0
    out_of_order_records: int = 0
    groups_observed: int = 0
    windows_emitted: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_records": self.input_records,
            "correlated_records": self.correlated_records,
            "skipped_non_update_records": self.skipped_non_update_records,
            "out_of_order_records": self.out_of_order_records,
            "groups_observed": self.groups_observed,
            "windows_emitted": self.windows_emitted,
        }


@dataclass(frozen=True)
class CorrelatorResult:
    """Output bundle containing deterministic correlated events, stats, and optional member records."""

    config: CorrelatorConfig
    events: list[CorrelatedEvent]
    stats: CorrelatorStats
    event_records: dict[str, list[NormalizedBGPRecord]] = field(default_factory=dict)


def _extract_group_value(record: NormalizedBGPRecord, grouping_key: str) -> str:
    if grouping_key == "global":
        return "global"
    if grouping_key == "collector":
        return f"collector:{record.collector_id or 'unknown'}"
    if grouping_key == "peer":
        return _peer_group_id(record)
    if grouping_key == "combined":
        coll = record.collector_id or "unknown"
        return f"collector:{coll}|{_peer_group_id(record)}"
    raise ValueError(f"Unsupported grouping_key: {grouping_key!r}")


def _peer_group_id(record: NormalizedBGPRecord) -> str:
    if record.peer_address is None and record.peer_asn is None:
        return "peer:unknown"
    addr = record.peer_address if record.peer_address is not None else "unknown_addr"
    asn = str(record.peer_asn) if record.peer_asn is not None else "unknown_asn"
    return f"peer:{addr}|asn:{asn}"


def _make_event_id(
    window_type: str,
    window_size_seconds: Optional[float],
    step_seconds: Optional[float],
    idle_timeout_seconds: Optional[float],
    grouping_key: str,
    group_value: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
) -> str:
    ws = f"{window_size_seconds:g}" if window_size_seconds is not None else "none"
    st = f"{step_seconds:g}" if step_seconds is not None else "none"
    it = f"{idle_timeout_seconds:g}" if idle_timeout_seconds is not None else "none"
    payload = (
        f"{window_type}|{ws}|{st}|{it}|"
        f"{grouping_key}|{group_value}|"
        f"{format_utc_iso(window_start_utc)}|{format_utc_iso(window_end_utc)}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"evt_{digest}"


def _window_starts_for_timestamp(
    ts_epoch: float,
    window_type: str,
    window_size: float,
    step: float,
) -> list[int]:
    """Return integer window indices `k` (window `[k*step, k*step + window_size)`) covering `ts_epoch`."""
    if window_type == "fixed":
        k = int(math.floor(ts_epoch / window_size))
        return [k]

    k_max = int(math.floor(ts_epoch / step))
    raw_min = (ts_epoch - window_size) / step
    k_min = int(math.floor(raw_min)) + 1
    indices: list[int] = []
    for k in range(k_min - 1, k_max + 2):
        w_start = k * step
        w_end = w_start + window_size
        if w_start <= ts_epoch < w_end:
            indices.append(k)
    return indices


class EventCorrelator:
    """Deterministic time-window correlator supporting fixed, sliding, idle_time, and hybrid windows."""

    def __init__(self, config: Optional[CorrelatorConfig] = None) -> None:
        self.config = config or CorrelatorConfig()

    def correlate(self, records: Iterable[NormalizedBGPRecord]) -> CorrelatorResult:
        """Group atomic BGP records into deterministic CorrelatedEvent windows."""
        cfg = self.config
        stats = CorrelatorStats()

        # Pass 1: filter & measure out-of-order arrivals before canonical sorting
        filtered: list[NormalizedBGPRecord] = []
        max_ts_seen: Optional[datetime] = None

        for rec in records:
            stats.input_records += 1
            is_update = rec.record_type in ("announcement", "withdrawal")
            is_peer_state = rec.record_type == "state" and rec.peer_state is not None
            keep = (
                is_update
                or cfg.include_non_update_records
                or (cfg.include_peer_state_records and is_peer_state)
            )
            if not keep:
                stats.skipped_non_update_records += 1
                continue

            if max_ts_seen is not None and rec.timestamp < max_ts_seen:
                stats.out_of_order_records += 1
            elif max_ts_seen is None or rec.timestamp > max_ts_seen:
                max_ts_seen = rec.timestamp

            filtered.append(rec)

        stats.correlated_records = len(filtered)
        if not filtered:
            return CorrelatorResult(config=cfg, events=[], stats=stats)

        # Canonical sort guarantees identical windows regardless of arrival permutation
        filtered.sort(key=lambda r: r.sort_key())

        if cfg.window_type in ("fixed", "sliding"):
            return self._correlate_grid_windows(filtered, stats)
        return self._correlate_dynamic_windows(filtered, stats)

    def _correlate_grid_windows(
        self,
        filtered: Sequence[NormalizedBGPRecord],
        stats: CorrelatorStats,
    ) -> CorrelatorResult:
        cfg = self.config
        window_size = float(cfg.window_size_seconds)
        step = float(cfg.step_seconds)

        buckets: dict[tuple[str, int], list[NormalizedBGPRecord]] = defaultdict(list)
        groups_seen: set[str] = set()

        for rec in filtered:
            group_val = _extract_group_value(rec, cfg.grouping_key)
            groups_seen.add(group_val)
            ts_epoch = rec.timestamp.timestamp()
            for k in _window_starts_for_timestamp(ts_epoch, cfg.window_type, window_size, step):
                buckets[(group_val, k)].append(rec)

        stats.groups_observed = len(groups_seen)

        events: list[CorrelatedEvent] = []
        event_records: dict[str, list[NormalizedBGPRecord]] = {}

        for (group_val, k) in sorted(buckets.keys(), key=lambda pair: (pair[1], pair[0])):
            bucket_records = buckets[(group_val, k)]
            w_start = datetime.fromtimestamp(k * step, tz=timezone.utc)
            w_end = w_start + timedelta(seconds=window_size)
            agg_wait = max(0.0, (w_end - bucket_records[0].timestamp).total_seconds())
            event = self._build_event(
                group_val=group_val,
                bucket_records=bucket_records,
                window_start=w_start,
                window_end=w_end,
                open_reason=f"{cfg.window_type}_window_start",
                close_reason=f"{cfg.window_type}_window_end",
                aggregation_wait_seconds=agg_wait,
            )
            if event is not None:
                events.append(event)
                if cfg.retain_member_records:
                    event_records[event.event_id] = list(bucket_records)

        stats.windows_emitted = len(events)
        return CorrelatorResult(config=cfg, events=events, stats=stats, event_records=event_records)

    def _correlate_dynamic_windows(
        self,
        filtered: Sequence[NormalizedBGPRecord],
        stats: CorrelatorStats,
    ) -> CorrelatorResult:
        """Correlate records using `idle_time` or `hybrid` dynamic windows per group."""
        cfg = self.config
        tau_idle = float(cfg.idle_timeout_seconds)
        max_duration = float(cfg.window_size_seconds) if cfg.window_type == "hybrid" else None

        by_group: dict[str, list[NormalizedBGPRecord]] = defaultdict(list)
        for rec in filtered:
            by_group[_extract_group_value(rec, cfg.grouping_key)].append(rec)

        stats.groups_observed = len(by_group)
        raw_windows: list[tuple[CorrelatedEvent, list[NormalizedBGPRecord]]] = []

        for group_val in sorted(by_group.keys()):
            recs = by_group[group_val]
            current_bucket: list[NormalizedBGPRecord] = [recs[0]]
            open_reason = "first_record_arrival"

            for rec in recs[1:]:
                first_ts = current_bucket[0].timestamp
                prev_ts = current_bucket[-1].timestamp
                gap_sec = (rec.timestamp - prev_ts).total_seconds()
                elapsed_sec = (rec.timestamp - first_ts).total_seconds()

                close_reason: Optional[str] = None
                w_end: Optional[datetime] = None

                if gap_sec > tau_idle:
                    close_reason = "idle_timeout"
                    w_end = prev_ts + timedelta(seconds=tau_idle)
                    if max_duration is not None:
                        max_end = first_ts + timedelta(seconds=max_duration)
                        if max_end < w_end:
                            w_end = max_end
                            close_reason = "max_window_duration"
                elif max_duration is not None and elapsed_sec >= max_duration:
                    close_reason = "max_window_duration"
                    w_end = first_ts + timedelta(seconds=max_duration)

                if close_reason is not None and w_end is not None:
                    w_start = first_ts
                    agg_wait = max(0.0, (w_end - first_ts).total_seconds())
                    ev = self._build_event(
                        group_val=group_val,
                        bucket_records=current_bucket,
                        window_start=w_start,
                        window_end=w_end,
                        open_reason=open_reason,
                        close_reason=close_reason,
                        aggregation_wait_seconds=agg_wait,
                    )
                    if ev is not None:
                        raw_windows.append((ev, list(current_bucket)))
                    current_bucket = [rec]
                    open_reason = f"after_{close_reason}"
                else:
                    current_bucket.append(rec)

            # Flush final window at stream EOF
            first_ts = current_bucket[0].timestamp
            last_ts = current_bucket[-1].timestamp
            w_end = last_ts + timedelta(seconds=tau_idle)
            if max_duration is not None:
                max_end = first_ts + timedelta(seconds=max_duration)
                if max_end < w_end:
                    w_end = max_end
            agg_wait = max(0.0, (w_end - first_ts).total_seconds())
            ev = self._build_event(
                group_val=group_val,
                bucket_records=current_bucket,
                window_start=first_ts,
                window_end=w_end,
                open_reason=open_reason,
                close_reason="stream_eof",
                aggregation_wait_seconds=agg_wait,
            )
            if ev is not None:
                raw_windows.append((ev, list(current_bucket)))

        # Sort emitted windows deterministically across all groups
        raw_windows.sort(key=lambda pair: (pair[0].window_start_utc, pair[0].group_value, pair[0].event_id))
        events = [pair[0] for pair in raw_windows]
        event_records: dict[str, list[NormalizedBGPRecord]] = {}
        if cfg.retain_member_records:
            for ev, mem in raw_windows:
                event_records[ev.event_id] = mem

        stats.windows_emitted = len(events)
        return CorrelatorResult(config=cfg, events=events, stats=stats, event_records=event_records)

    def _build_event(
        self,
        group_val: str,
        bucket_records: Sequence[NormalizedBGPRecord],
        window_start: datetime,
        window_end: datetime,
        open_reason: str,
        close_reason: str,
        aggregation_wait_seconds: float,
    ) -> Optional[CorrelatedEvent]:
        cfg = self.config

        ann_count = 0
        wd_count = 0
        other_count = 0
        peer_state_count = 0
        peer_down_count = 0
        peer_up_count = 0

        prefixes: set[str] = set()
        peers: set[str] = set()
        source_types: set[str] = set()
        source_ids: set[str] = set()
        collectors: set[str] = set()

        missing_prefix = 0
        missing_as_path = 0
        missing_peer_state = 0

        for rec in bucket_records:
            if rec.record_type == "announcement":
                ann_count += 1
            elif rec.record_type == "withdrawal":
                wd_count += 1
            else:
                other_count += 1

            if rec.peer_state is not None:
                peer_state_count += 1
                st_lower = rec.peer_state.lower()
                if st_lower == "down" or "->idle" in st_lower or "->active" in st_lower:
                    peer_down_count += 1
                elif st_lower == "up" or "->established" in st_lower:
                    peer_up_count += 1
            else:
                missing_peer_state += 1

            if rec.prefix is not None:
                prefixes.add(rec.prefix)
            else:
                missing_prefix += 1

            if rec.as_path is None:
                missing_as_path += 1

            peers.add(_peer_group_id(rec))
            source_types.add(rec.source_type)
            source_ids.add(rec.source_id)
            if rec.collector_id is not None:
                collectors.add(rec.collector_id)

        update_count = ann_count + wd_count
        effective_count = update_count + (peer_state_count if cfg.include_peer_state_records else 0)
        if effective_count < cfg.min_updates and not (
            cfg.include_non_update_records and len(bucket_records) >= cfg.min_updates
        ):
            return None

        first_rec_utc = bucket_records[0].timestamp
        last_rec_utc = bucket_records[-1].timestamp

        event_id = _make_event_id(
            window_type=cfg.window_type,
            window_size_seconds=cfg.window_size_seconds,
            step_seconds=cfg.step_seconds,
            idle_timeout_seconds=cfg.idle_timeout_seconds,
            grouping_key=cfg.grouping_key,
            group_value=group_val,
            window_start_utc=window_start,
            window_end_utc=window_end,
        )

        return CorrelatedEvent(
            event_id=event_id,
            window_type=cfg.window_type,
            window_size_seconds=cfg.window_size_seconds,
            step_seconds=cfg.step_seconds,
            idle_timeout_seconds=cfg.idle_timeout_seconds,
            grouping_key=cfg.grouping_key,
            group_value=group_val,
            window_start_utc=window_start,
            window_end_utc=window_end,
            first_record_utc=first_rec_utc,
            last_record_utc=last_rec_utc,
            open_reason=open_reason,
            close_reason=close_reason,
            aggregation_wait_seconds=round(aggregation_wait_seconds, 6),
            update_count=update_count,
            announcement_count=ann_count,
            withdrawal_count=wd_count,
            other_record_count=other_count,
            peer_state_event_count=peer_state_count,
            peer_down_count=peer_down_count,
            peer_up_count=peer_up_count,
            withdrawal_announcement_ratio=safe_ratio(wd_count, ann_count),
            unique_prefix_count=len(prefixes),
            unique_peer_count=len(peers),
            source_types=tuple(sorted(source_types)),
            source_ids=tuple(sorted(source_ids)),
            collectors=tuple(sorted(collectors)),
            data_quality={
                "missing_prefix_count": missing_prefix,
                "missing_as_path_count": missing_as_path,
                "missing_peer_state_count": missing_peer_state,
            },
        )
