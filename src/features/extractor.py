"""Observability-Aware Feature Extractor for correlated BGP events (Phase C).

Implements all structural, temporal, and statistical features from SPEC.md while
strictly enforcing AGENTS.md Rule 5 and ADR-006:
- Unavailable attributes remain `None` (`null` / `NaN`), NEVER `0` or `False`.
- Explicit availability masks (`avail_*`) record whether each feature family was
  genuinely observable in the underlying source stream (BMP vs MRT).
- In MRT streams, `peer_state_change_count`, `peer_down_count`, and `peer_up_count`
  are strictly `None` with `avail_peer_state = False`, preventing downstream XAI
  (TreeSHAP) from falsely interpreting MRT records as observed session stability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.bgp.models import CorrelatedEvent, NormalizedBGPRecord, format_utc_iso
from src.features.basic import jaccard_similarity, safe_ratio

if TYPE_CHECKING:
    from src.correlation.correlator import CorrelatorResult


@dataclass(frozen=True)
class FeatureExtractionConfig:
    """Configuration for window-level feature extraction."""

    sub_bin_seconds: float = 1.0
    sub_burst_min_updates: int = 2

    def __post_init__(self) -> None:
        if self.sub_bin_seconds <= 0:
            raise ValueError("sub_bin_seconds must be > 0")
        if self.sub_burst_min_updates < 1:
            raise ValueError("sub_burst_min_updates must be >= 1")


@dataclass(frozen=True)
class EventFeatureVector:
    """Observability-aware feature vector for one CorrelatedEvent (without Ground Truth)."""

    # Identity & correlation provenance (not model features)
    event_id: str
    source_type: str  # "bmp", "mrt", or "mixed"
    window_type: str
    grouping_key: str
    group_value: str
    window_start_utc: str
    window_end_utc: str
    first_record_utc: str
    last_record_utc: str
    open_reason: str
    close_reason: str
    aggregation_wait_seconds: float
    feature_extraction_latency_ms: float

    # Core SPEC.md volume & prefix features
    update_count: int
    announcement_count: int
    withdrawal_count: int
    withdrawal_announcement_ratio: Optional[float]
    announcement_fraction: Optional[float]
    withdrawal_fraction: Optional[float]
    unique_prefix_count: int
    unique_peer_count: int
    updates_per_prefix: Optional[float]
    prefix_recurrence: Optional[float]  # fraction of unique prefixes updated >= 2 times
    prefix_recurrence_count: int
    max_updates_per_prefix: Optional[int]

    # Temporal & burst features
    window_duration_seconds: float
    burst_duration: float  # seconds between first and last record in the window
    burst_count: int  # number of contiguous active sub-bins with >= sub_burst_min_updates
    update_rate_per_sec: Optional[float]
    inter_arrival_mean: Optional[float]
    inter_arrival_std: Optional[float]

    # Overlap / Jaccard features
    prefix_overlap_ann_wd: Optional[float]  # J(announced_prefixes, withdrawn_prefixes)
    prefix_overlap_prev_window: Optional[float]  # J(curr_prefixes, prev_window_prefixes_of_group)

    # Structural path & attribute change features (None when unobserved!)
    as_path_change_count: Optional[int]
    as_path_length_mean: Optional[float]
    as_path_length_std: Optional[float]
    as_path_length_delta_prev_window: Optional[float]
    origin_as_change_count: Optional[int]
    next_hop_change_count: Optional[int]
    med_change_count: Optional[int]
    med_present_fraction: Optional[float]
    community_change_count: Optional[int]
    community_present_fraction: Optional[float]

    # Peer-state features (STRICTLY observability-aware: None for MRT!)
    peer_state_change_count: Optional[int]
    peer_down_count: Optional[int]
    peer_up_count: Optional[int]

    # Explicit availability mask
    avail_peer_state: bool
    avail_as_path: bool
    avail_next_hop: bool
    avail_prefix: bool
    avail_med: bool
    avail_communities: bool
    avail_prev_window_overlap: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "update_count",
    "announcement_count",
    "withdrawal_count",
    "withdrawal_announcement_ratio",
    "announcement_fraction",
    "withdrawal_fraction",
    "unique_prefix_count",
    "unique_peer_count",
    "updates_per_prefix",
    "prefix_recurrence",
    "prefix_recurrence_count",
    "max_updates_per_prefix",
    "window_duration_seconds",
    "burst_duration",
    "burst_count",
    "update_rate_per_sec",
    "inter_arrival_mean",
    "inter_arrival_std",
    "prefix_overlap_ann_wd",
    "prefix_overlap_prev_window",
    "as_path_change_count",
    "as_path_length_mean",
    "as_path_length_std",
    "as_path_length_delta_prev_window",
    "origin_as_change_count",
    "next_hop_change_count",
    "med_change_count",
    "med_present_fraction",
    "community_change_count",
    "community_present_fraction",
    "peer_state_change_count",
    "peer_down_count",
    "peer_up_count",
)

AVAILABILITY_MASK_COLUMNS: tuple[str, ...] = (
    "avail_peer_state",
    "avail_as_path",
    "avail_next_hop",
    "avail_prefix",
    "avail_med",
    "avail_communities",
    "avail_prev_window_overlap",
)


def _compute_burst_count(
    timestamps_sec: Sequence[float],
    sub_bin_seconds: float,
    min_updates: int,
) -> int:
    if not timestamps_sec:
        return 0
    origin = timestamps_sec[0]
    bin_counts: Counter[int] = Counter()
    for ts in timestamps_sec:
        idx = int(math.floor((ts - origin) / sub_bin_seconds))
        bin_counts[idx] += 1

    active_bins = sorted(idx for idx, cnt in bin_counts.items() if cnt >= min_updates)
    if not active_bins:
        return 0

    bursts = 1
    for prev_b, curr_b in zip(active_bins, active_bins[1:]):
        if curr_b > prev_b + 1:
            bursts += 1
    return bursts


def _peer_key(rec: NormalizedBGPRecord) -> str:
    return f"{rec.peer_address or 'unknown'}|{rec.peer_asn if rec.peer_asn is not None else 'unknown'}"


def extract_event_features(
    event: CorrelatedEvent,
    records: Sequence[NormalizedBGPRecord],
    prev_window_prefixes: Optional[set[str]] = None,
    prev_as_path_length_mean: Optional[float] = None,
    config: Optional[FeatureExtractionConfig] = None,
) -> tuple[EventFeatureVector, set[str], Optional[float]]:
    """Extract an observability-aware feature vector for a single CorrelatedEvent."""
    t0 = time.perf_counter()
    cfg = config or FeatureExtractionConfig()

    sorted_recs = sorted(records, key=lambda r: r.sort_key())

    # Determine dominant source_type cleanly
    if len(event.source_types) == 1:
        source_type = event.source_types[0]
    elif len(event.source_types) > 1:
        source_type = "mixed"
    else:
        source_type = "unknown"

    ann_prefixes: set[str] = set()
    wd_prefixes: set[str] = set()
    prefix_update_counts: Counter[str] = Counter()
    update_timestamps: list[float] = []
    all_timestamps: list[float] = []

    # Structural transition tracking
    as_path_observed = 0
    as_path_lengths: list[int] = []
    last_as_path: dict[tuple[str, str], tuple[int, ...]] = {}
    as_path_changes = 0
    origin_as_changes = 0

    next_hop_observed = 0
    last_next_hop: dict[tuple[str, str], str] = {}
    next_hop_changes = 0

    med_observed = 0
    last_med: dict[tuple[str, str], int] = {}
    med_changes = 0

    comm_observed = 0
    last_comm: dict[tuple[str, str], tuple[str, ...]] = {}
    comm_changes = 0

    for rec in sorted_recs:
        ts_sec = rec.timestamp.timestamp()
        all_timestamps.append(ts_sec)

        is_ann = rec.record_type == "announcement"
        is_wd = rec.record_type == "withdrawal"
        if is_ann or is_wd:
            update_timestamps.append(ts_sec)

        if rec.prefix is not None:
            if is_ann:
                ann_prefixes.add(rec.prefix)
                prefix_update_counts[rec.prefix] += 1
            elif is_wd:
                wd_prefixes.add(rec.prefix)
                prefix_update_counts[rec.prefix] += 1

        pk = _peer_key(rec)
        if rec.prefix is not None and rec.as_path is not None:
            as_path_observed += 1
            as_path_lengths.append(len(rec.as_path))
            key = (pk, rec.prefix)
            cur = tuple(rec.as_path)
            if key in last_as_path and last_as_path[key] != cur:
                as_path_changes += 1
                prev_orig = last_as_path[key][-1] if last_as_path[key] else None
                cur_orig = cur[-1] if cur else None
                if prev_orig != cur_orig:
                    origin_as_changes += 1
            last_as_path[key] = cur

        if rec.prefix is not None and rec.next_hop is not None:
            next_hop_observed += 1
            key = (pk, rec.prefix)
            if key in last_next_hop and last_next_hop[key] != rec.next_hop:
                next_hop_changes += 1
            last_next_hop[key] = rec.next_hop

        if rec.prefix is not None and "med" in rec.attributes and rec.attributes["med"] is not None:
            med_observed += 1
            med_val = int(rec.attributes["med"])
            key = (pk, rec.prefix)
            if key in last_med and last_med[key] != med_val:
                med_changes += 1
            last_med[key] = med_val

        if rec.prefix is not None and "communities" in rec.attributes and rec.attributes["communities"] is not None:
            comm_observed += 1
            comm_val = tuple(sorted(str(c) for c in rec.attributes["communities"]))
            key = (pk, rec.prefix)
            if key in last_comm and last_comm[key] != comm_val:
                comm_changes += 1
            last_comm[key] = comm_val

    all_prefixes = ann_prefixes | wd_prefixes
    unique_prefix_count = len(all_prefixes)
    avail_prefix = unique_prefix_count > 0

    recurrent_prefixes = sum(1 for c in prefix_update_counts.values() if c >= 2)
    prefix_recurrence = safe_ratio(recurrent_prefixes, unique_prefix_count)
    max_upd_per_prefix = max(prefix_update_counts.values()) if prefix_update_counts else None

    # Inter-arrival statistics on all records in the window
    if len(all_timestamps) >= 2:
        iats = np.diff(np.asarray(all_timestamps, dtype=float))
        iat_mean: Optional[float] = float(np.mean(iats))
        iat_std: Optional[float] = float(np.std(iats, ddof=0))
    else:
        iat_mean = None
        iat_std = None

    window_dur = max(0.0, (event.window_end_utc - event.window_start_utc).total_seconds())
    burst_dur = max(0.0, (event.last_record_utc - event.first_record_utc).total_seconds())
    burst_cnt = _compute_burst_count(
        update_timestamps,
        sub_bin_seconds=cfg.sub_bin_seconds,
        min_updates=cfg.sub_burst_min_updates,
    )
    update_rate = safe_ratio(event.update_count, window_dur) if window_dur > 0 else None

    overlap_ann_wd = jaccard_similarity(ann_prefixes, wd_prefixes, empty_value=None)
    if prev_window_prefixes is not None:
        overlap_prev = jaccard_similarity(all_prefixes, prev_window_prefixes, empty_value=None)
        avail_prev = overlap_prev is not None
    else:
        overlap_prev = None
        avail_prev = False

    # Observability-aware path/attribute features
    avail_as_path = as_path_observed > 0
    as_path_change_val: Optional[int] = as_path_changes if avail_as_path else None
    origin_change_val: Optional[int] = origin_as_changes if avail_as_path else None
    as_len_mean: Optional[float] = float(np.mean(as_path_lengths)) if avail_as_path else None
    as_len_std: Optional[float] = float(np.std(as_path_lengths, ddof=0)) if avail_as_path else None
    as_len_delta: Optional[float] = (
        round(as_len_mean - prev_as_path_length_mean, 6)
        if (as_len_mean is not None and prev_as_path_length_mean is not None)
        else None
    )

    avail_next_hop = next_hop_observed > 0
    nh_change_val: Optional[int] = next_hop_changes if avail_next_hop else None

    avail_med = med_observed > 0
    med_change_val: Optional[int] = med_changes if avail_med else None
    med_present_frac: Optional[float] = (
        safe_ratio(med_observed, event.announcement_count)
        if event.announcement_count > 0
        else None
    )

    avail_comm = comm_observed > 0
    comm_change_val: Optional[int] = comm_changes if avail_comm else None
    comm_present_frac: Optional[float] = (
        safe_ratio(comm_observed, event.announcement_count)
        if event.announcement_count > 0
        else None
    )

    # STRICT Observability-Aware peer_state (AGENTS.md Rule 5 & ADR-006):
    # Only BMP provides local peer-session observability; MRT must NEVER report 0 as "no peer down".
    if source_type == "bmp":
        avail_peer_state = True
        ps_changes: Optional[int] = event.peer_state_event_count
        ps_down: Optional[int] = event.peer_down_count
        ps_up: Optional[int] = event.peer_up_count
    else:
        avail_peer_state = False
        ps_changes = None
        ps_down = None
        ps_up = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    vec = EventFeatureVector(
        event_id=event.event_id,
        source_type=source_type,
        window_type=event.window_type,
        grouping_key=event.grouping_key,
        group_value=event.group_value,
        window_start_utc=format_utc_iso(event.window_start_utc),
        window_end_utc=format_utc_iso(event.window_end_utc),
        first_record_utc=format_utc_iso(event.first_record_utc),
        last_record_utc=format_utc_iso(event.last_record_utc),
        open_reason=event.open_reason,
        close_reason=event.close_reason,
        aggregation_wait_seconds=event.aggregation_wait_seconds,
        feature_extraction_latency_ms=round(elapsed_ms, 4),
        update_count=event.update_count,
        announcement_count=event.announcement_count,
        withdrawal_count=event.withdrawal_count,
        withdrawal_announcement_ratio=event.withdrawal_announcement_ratio,
        announcement_fraction=safe_ratio(event.announcement_count, event.update_count),
        withdrawal_fraction=safe_ratio(event.withdrawal_count, event.update_count),
        unique_prefix_count=unique_prefix_count,
        unique_peer_count=event.unique_peer_count,
        updates_per_prefix=safe_ratio(event.update_count, unique_prefix_count),
        prefix_recurrence=prefix_recurrence,
        prefix_recurrence_count=recurrent_prefixes,
        max_updates_per_prefix=max_upd_per_prefix,
        window_duration_seconds=round(window_dur, 6),
        burst_duration=round(burst_dur, 6),
        burst_count=burst_cnt,
        update_rate_per_sec=update_rate,
        inter_arrival_mean=iat_mean,
        inter_arrival_std=iat_std,
        prefix_overlap_ann_wd=overlap_ann_wd,
        prefix_overlap_prev_window=overlap_prev,
        as_path_change_count=as_path_change_val,
        as_path_length_mean=as_len_mean,
        as_path_length_std=as_len_std,
        as_path_length_delta_prev_window=as_len_delta,
        origin_as_change_count=origin_change_val,
        next_hop_change_count=nh_change_val,
        med_change_count=med_change_val,
        med_present_fraction=med_present_frac,
        community_change_count=comm_change_val,
        community_present_fraction=comm_present_frac,
        peer_state_change_count=ps_changes,
        peer_down_count=ps_down,
        peer_up_count=ps_up,
        avail_peer_state=avail_peer_state,
        avail_as_path=avail_as_path,
        avail_next_hop=avail_next_hop,
        avail_prefix=avail_prefix,
        avail_med=avail_med,
        avail_communities=avail_comm,
        avail_prev_window_overlap=avail_prev,
    )
    return vec, all_prefixes, as_len_mean


def extract_features_from_correlation(
    correlator_result: CorrelatorResult,
    config: Optional[FeatureExtractionConfig] = None,
) -> list[EventFeatureVector]:
    """Extract deterministic feature vectors for all events in a CorrelatorResult.

    Requires `CorrelatorConfig(retain_member_records=True)`.
    Tracks `prev_window_prefixes` and `prev_as_path_length_mean` sequentially per `group_value`.
    """
    if correlator_result.events and not correlator_result.event_records:
        raise ValueError(
            "CorrelatorResult has no retained member records; run EventCorrelator with retain_member_records=True."
        )

    cfg = config or FeatureExtractionConfig()
    prev_prefixes_by_group: dict[str, set[str]] = {}
    prev_as_len_by_group: dict[str, Optional[float]] = {}
    vectors: list[EventFeatureVector] = []

    for ev in correlator_result.events:
        members = correlator_result.event_records.get(ev.event_id, [])
        prev_set = prev_prefixes_by_group.get(ev.group_value)
        prev_as_len = prev_as_len_by_group.get(ev.group_value)
        vec, curr_prefixes, curr_as_len = extract_event_features(
            event=ev,
            records=members,
            prev_window_prefixes=prev_set,
            prev_as_path_length_mean=prev_as_len,
            config=cfg,
        )
        prev_prefixes_by_group[ev.group_value] = curr_prefixes
        if curr_as_len is not None:
            prev_as_len_by_group[ev.group_value] = curr_as_len
        vectors.append(vec)

    return vectors


def feature_vectors_to_dataframe(vectors: Sequence[EventFeatureVector]) -> pd.DataFrame:
    """Convert feature vectors to a pandas DataFrame preserving NaN/None for unavailable features."""
    if not vectors:
        return pd.DataFrame()
    return pd.DataFrame([v.to_dict() for v in vectors])


def export_feature_vectors(
    vectors: Sequence[EventFeatureVector],
    output_dir: Path | str,
    stem: str = "features",
    fmt: str = "both",
) -> dict[str, Path]:
    """Save extracted feature vectors to JSONL and/or Parquet."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if fmt in ("jsonl", "both"):
        jp = out / f"{stem}.jsonl"
        with jp.open("w", encoding="utf-8") as fh:
            for v in vectors:
                fh.write(json.dumps(v.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
        written["jsonl"] = jp

    if fmt in ("parquet", "both"):
        pp = out / f"{stem}.parquet"
        df = feature_vectors_to_dataframe(vectors)
        df.to_parquet(pp, index=False)
        written["parquet"] = pp

    return written
