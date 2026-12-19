"""Exploratory analysis tools for normalized BGP event streams (Phase A).

Computes:
- UPDATE volume over time (total, announcements, withdrawals, unique prefixes, unique peers)
- Inter-arrival time (IAT) distribution (seconds, quantiles, zero-IAT share)
- Observed bursts across multiple absolute and robust z-score thresholds
  (strictly non-causal: observed volume spikes do NOT imply peer failure, reconnect,
  or policy change without external Ground Truth)
- Prefix recurrence (repeated modifications of the same prefix)
- AS_PATH changes per (peer, prefix) where AS_PATH is observed
- Field availability / missing-attribute audit
- CSV/JSON reports and matplotlib figures
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bgp.models import (
    CANONICAL_OPTIONAL_FIELDS,
    NormalizedBGPRecord,
    format_utc_iso,
)
from src.features.basic import safe_ratio

NON_CAUSAL_DISCLAIMER = (
    "Observed volume bursts in public BGP streams (RIPE RIS / RouteViews) represent "
    "statistical activity spikes only and MUST NOT be interpreted as confirmed peer failures, "
    "client reconnects, or policy changes without independent Ground Truth."
)


@dataclass(frozen=True)
class ExplorationConfig:
    """Configuration parameters for exploratory BGP data analysis."""

    time_bin_seconds: int = 10
    burst_zscore_thresholds: tuple[float, ...] = (3.0, 5.0, 10.0)
    burst_abs_thresholds: tuple[int, ...] = (500, 1000, 5000)
    top_n_prefixes: int = 20
    top_n_peers: int = 20

    def __post_init__(self) -> None:
        if self.time_bin_seconds <= 0:
            raise ValueError("time_bin_seconds must be > 0")


@dataclass
class ExplorationResult:
    """Structured output of exploratory analysis."""

    summary: dict[str, Any]
    timeseries_df: pd.DataFrame
    bursts_df: pd.DataFrame
    top_prefixes_df: pd.DataFrame
    top_peers_df: pd.DataFrame
    as_path_changes_df: pd.DataFrame
    inter_arrival_seconds: np.ndarray = field(repr=False)
    prefix_update_counts: np.ndarray = field(repr=False)


def _peer_label(rec: NormalizedBGPRecord) -> str:
    addr = rec.peer_address if rec.peer_address is not None else "unknown_addr"
    asn = f"AS{rec.peer_asn}" if rec.peer_asn is not None else "ASunknown"
    return f"{addr} ({asn})"


def _compute_inter_arrival_stats(iats: np.ndarray) -> dict[str, Any]:
    if iats.size == 0:
        return {
            "count": 0,
            "min_seconds": None,
            "p25_seconds": None,
            "median_seconds": None,
            "mean_seconds": None,
            "std_seconds": None,
            "p75_seconds": None,
            "p95_seconds": None,
            "p99_seconds": None,
            "max_seconds": None,
            "zero_iat_count": 0,
            "zero_iat_fraction": None,
        }
    zero_count = int(np.sum(iats == 0.0))
    return {
        "count": int(iats.size),
        "min_seconds": float(np.min(iats)),
        "p25_seconds": float(np.percentile(iats, 25)),
        "median_seconds": float(np.median(iats)),
        "mean_seconds": float(np.mean(iats)),
        "std_seconds": float(np.std(iats, ddof=0)),
        "p75_seconds": float(np.percentile(iats, 75)),
        "p95_seconds": float(np.percentile(iats, 95)),
        "p99_seconds": float(np.percentile(iats, 99)),
        "max_seconds": float(np.max(iats)),
        "zero_iat_count": zero_count,
        "zero_iat_fraction": safe_ratio(zero_count, int(iats.size)),
    }


def _detect_bursts(
    ts_df: pd.DataFrame,
    config: ExplorationConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = [
        "threshold_type",
        "threshold_value",
        "bin_start_utc",
        "update_count",
        "announcement_count",
        "withdrawal_count",
        "unique_prefixes",
        "unique_peers",
        "robust_zscore",
    ]
    if ts_df.empty:
        return pd.DataFrame(columns=columns), {
            "median_updates_per_bin": None,
            "mad_updates_per_bin": None,
            "by_threshold": {},
            "causal_interpretation": NON_CAUSAL_DISCLAIMER,
        }

    counts = ts_df["update_count"].to_numpy(dtype=float)
    median = float(np.median(counts))
    mad = float(np.median(np.abs(counts - median)))
    # Consistent estimator for normal std from MAD; fall back to std if MAD == 0
    std_fallback = float(np.std(counts, ddof=0))
    scale = 1.4826 * mad if mad > 0 else std_fallback

    if scale > 0:
        zscores = (counts - median) / scale
    else:
        zscores = np.zeros_like(counts)

    rows: list[dict[str, Any]] = []
    by_threshold: dict[str, int] = {}

    for z_thr in sorted(config.burst_zscore_thresholds):
        key = f"robust_zscore>={z_thr:g}"
        mask = zscores >= z_thr
        by_threshold[key] = int(np.sum(mask))
        for idx in np.where(mask)[0]:
            row = ts_df.iloc[int(idx)]
            rows.append(
                {
                    "threshold_type": "robust_zscore",
                    "threshold_value": float(z_thr),
                    "bin_start_utc": row["bin_start_utc"],
                    "update_count": int(row["update_count"]),
                    "announcement_count": int(row["announcement_count"]),
                    "withdrawal_count": int(row["withdrawal_count"]),
                    "unique_prefixes": int(row["unique_prefixes"]),
                    "unique_peers": int(row["unique_peers"]),
                    "robust_zscore": round(float(zscores[int(idx)]), 4),
                }
            )

    for abs_thr in sorted(config.burst_abs_thresholds):
        key = f"updates_per_bin>={abs_thr}"
        mask = counts >= abs_thr
        by_threshold[key] = int(np.sum(mask))
        for idx in np.where(mask)[0]:
            row = ts_df.iloc[int(idx)]
            rows.append(
                {
                    "threshold_type": "absolute_updates_per_bin",
                    "threshold_value": float(abs_thr),
                    "bin_start_utc": row["bin_start_utc"],
                    "update_count": int(row["update_count"]),
                    "announcement_count": int(row["announcement_count"]),
                    "withdrawal_count": int(row["withdrawal_count"]),
                    "unique_prefixes": int(row["unique_prefixes"]),
                    "unique_peers": int(row["unique_peers"]),
                    "robust_zscore": round(float(zscores[int(idx)]), 4),
                }
            )

    bursts_df = pd.DataFrame(rows, columns=columns)
    burst_summary = {
        "median_updates_per_bin": median,
        "mad_updates_per_bin": mad,
        "std_updates_per_bin": std_fallback,
        "scale_used_for_robust_zscore": scale,
        "by_threshold": by_threshold,
        "causal_interpretation": NON_CAUSAL_DISCLAIMER,
    }
    return bursts_df, burst_summary


def analyze_normalized_records(
    records: Sequence[NormalizedBGPRecord],
    config: Optional[ExplorationConfig] = None,
    provenance: Optional[dict[str, Any]] = None,
) -> ExplorationResult:
    """Run deterministic exploratory analysis on a sequence of NormalizedBGPRecord."""
    cfg = config or ExplorationConfig()
    sorted_records = sorted(records, key=lambda r: r.sort_key())
    total = len(sorted_records)

    # Counts & sets
    record_type_counts: Counter[str] = Counter()
    source_type_counts: Counter[str] = Counter()
    collector_counts: Counter[str] = Counter()
    prefix_total: Counter[str] = Counter()
    prefix_ann: Counter[str] = Counter()
    prefix_wd: Counter[str] = Counter()
    peer_total: Counter[str] = Counter()
    peer_ann: Counter[str] = Counter()
    peer_wd: Counter[str] = Counter()
    peer_prefixes: dict[str, set[str]] = defaultdict(set)
    unique_peer_addresses: set[str] = set()
    unique_peer_asns: set[int] = set()

    # Field observability counters
    field_observed: Counter[str] = Counter()
    field_missing: Counter[str] = Counter()

    # Time bins
    bin_size = cfg.time_bin_seconds
    bin_updates: Counter[int] = Counter()
    bin_ann: Counter[int] = Counter()
    bin_wd: Counter[int] = Counter()
    bin_other: Counter[int] = Counter()
    bin_prefixes: dict[int, set[str]] = defaultdict(set)
    bin_peers: dict[int, set[str]] = defaultdict(set)

    # AS_PATH transition tracking per (peer_label, prefix) for records where AS_PATH is observed
    last_as_path: dict[tuple[str, str], tuple[int, ...]] = {}
    as_path_transitions: Counter[tuple[str, str]] = Counter()
    as_path_origin_changes: Counter[tuple[str, str]] = Counter()
    as_path_unique_sets: dict[tuple[str, str], set[tuple[int, ...]]] = defaultdict(set)
    total_as_path_transitions = 0
    total_origin_as_changes = 0

    timestamps_epoch: list[float] = []

    for rec in sorted_records:
        ts_sec = rec.timestamp.timestamp()
        timestamps_epoch.append(ts_sec)

        record_type_counts[rec.record_type] += 1
        source_type_counts[rec.source_type] += 1
        if rec.collector_id is not None:
            collector_counts[rec.collector_id] += 1

        for f in CANONICAL_OPTIONAL_FIELDS:
            if getattr(rec, f) is not None:
                field_observed[f] += 1
            else:
                field_missing[f] += 1

        b_idx = int(math.floor(ts_sec / bin_size)) * bin_size
        is_update = rec.record_type in ("announcement", "withdrawal")
        if is_update:
            bin_updates[b_idx] += 1
        if rec.record_type == "announcement":
            bin_ann[b_idx] += 1
        elif rec.record_type == "withdrawal":
            bin_wd[b_idx] += 1
        else:
            bin_other[b_idx] += 1

        p_lbl = _peer_label(rec)
        if rec.peer_address is not None:
            unique_peer_addresses.add(rec.peer_address)
        if rec.peer_asn is not None:
            unique_peer_asns.add(rec.peer_asn)

        peer_total[p_lbl] += 1
        bin_peers[b_idx].add(p_lbl)
        if rec.record_type == "announcement":
            peer_ann[p_lbl] += 1
        elif rec.record_type == "withdrawal":
            peer_wd[p_lbl] += 1

        if rec.prefix is not None:
            prefix_total[rec.prefix] += 1
            bin_prefixes[b_idx].add(rec.prefix)
            peer_prefixes[p_lbl].add(rec.prefix)
            if rec.record_type == "announcement":
                prefix_ann[rec.prefix] += 1
            elif rec.record_type == "withdrawal":
                prefix_wd[rec.prefix] += 1

        # Track AS_PATH changes only when both prefix and as_path are genuinely observed
        if rec.prefix is not None and rec.as_path is not None:
            key = (p_lbl, rec.prefix)
            current_path = tuple(rec.as_path)
            as_path_unique_sets[key].add(current_path)
            if key in last_as_path and last_as_path[key] != current_path:
                as_path_transitions[key] += 1
                total_as_path_transitions += 1
                prev_origin = last_as_path[key][-1] if last_as_path[key] else None
                curr_origin = current_path[-1] if current_path else None
                if prev_origin != curr_origin:
                    as_path_origin_changes[key] += 1
                    total_origin_as_changes += 1
            last_as_path[key] = current_path

    # Build contiguous time series across observed span
    ts_rows: list[dict[str, Any]] = []
    if bin_updates or bin_other:
        all_bins = sorted(set(bin_updates.keys()) | set(bin_other.keys()))
        first_bin = all_bins[0]
        last_bin = all_bins[-1]
        for b in range(first_bin, last_bin + bin_size, bin_size):
            b_dt = datetime.fromtimestamp(b, tz=timezone.utc)
            ts_rows.append(
                {
                    "bin_start_utc": format_utc_iso(b_dt),
                    "bin_epoch_sec": b,
                    "update_count": int(bin_updates.get(b, 0)),
                    "announcement_count": int(bin_ann.get(b, 0)),
                    "withdrawal_count": int(bin_wd.get(b, 0)),
                    "other_count": int(bin_other.get(b, 0)),
                    "unique_prefixes": len(bin_prefixes.get(b, set())),
                    "unique_peers": len(bin_peers.get(b, set())),
                }
            )
    ts_df = pd.DataFrame(
        ts_rows,
        columns=[
            "bin_start_utc",
            "bin_epoch_sec",
            "update_count",
            "announcement_count",
            "withdrawal_count",
            "other_count",
            "unique_prefixes",
            "unique_peers",
        ],
    )

    # Inter-arrival times (seconds) on sorted UTC timestamps
    if len(timestamps_epoch) >= 2:
        ts_arr = np.asarray(timestamps_epoch, dtype=float)
        iats = np.diff(ts_arr)
    else:
        iats = np.asarray([], dtype=float)
    iat_stats = _compute_inter_arrival_stats(iats)

    # Bursts at multiple thresholds (non-causal)
    bursts_df, burst_summary = _detect_bursts(ts_df, cfg)

    # Prefix recurrence
    prefix_counts_arr = np.asarray(list(prefix_total.values()), dtype=int)
    unique_prefix_count = len(prefix_total)
    recurrent_ge2 = int(np.sum(prefix_counts_arr >= 2)) if prefix_counts_arr.size else 0
    recurrent_ge5 = int(np.sum(prefix_counts_arr >= 5)) if prefix_counts_arr.size else 0
    recurrent_ge10 = int(np.sum(prefix_counts_arr >= 10)) if prefix_counts_arr.size else 0

    top_prefix_rows = []
    for pfx, cnt in sorted(prefix_total.items(), key=lambda kv: (-kv[1], kv[0]))[: cfg.top_n_prefixes]:
        a_cnt = int(prefix_ann.get(pfx, 0))
        w_cnt = int(prefix_wd.get(pfx, 0))
        top_prefix_rows.append(
            {
                "prefix": pfx,
                "total_records": int(cnt),
                "announcement_count": a_cnt,
                "withdrawal_count": w_cnt,
                "withdrawal_announcement_ratio": safe_ratio(w_cnt, a_cnt),
            }
        )
    top_prefixes_df = pd.DataFrame(
        top_prefix_rows,
        columns=[
            "prefix",
            "total_records",
            "announcement_count",
            "withdrawal_count",
            "withdrawal_announcement_ratio",
        ],
    )

    # Top peers
    top_peer_rows = []
    for peer_id, cnt in sorted(peer_total.items(), key=lambda kv: (-kv[1], kv[0]))[: cfg.top_n_peers]:
        a_cnt = int(peer_ann.get(peer_id, 0))
        w_cnt = int(peer_wd.get(peer_id, 0))
        top_peer_rows.append(
            {
                "peer": peer_id,
                "total_records": int(cnt),
                "announcement_count": a_cnt,
                "withdrawal_count": w_cnt,
                "unique_prefixes": len(peer_prefixes.get(peer_id, set())),
                "withdrawal_announcement_ratio": safe_ratio(w_cnt, a_cnt),
            }
        )
    top_peers_df = pd.DataFrame(
        top_peer_rows,
        columns=[
            "peer",
            "total_records",
            "announcement_count",
            "withdrawal_count",
            "unique_prefixes",
            "withdrawal_announcement_ratio",
        ],
    )

    # AS_PATH changes table
    as_change_rows = []
    for (p_lbl, pfx), trans_cnt in sorted(
        as_path_transitions.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
    )[: cfg.top_n_prefixes]:
        as_change_rows.append(
            {
                "peer": p_lbl,
                "prefix": pfx,
                "as_path_change_count": int(trans_cnt),
                "origin_as_change_count": int(as_path_origin_changes.get((p_lbl, pfx), 0)),
                "distinct_as_paths": len(as_path_unique_sets[(p_lbl, pfx)]),
            }
        )
    as_path_changes_df = pd.DataFrame(
        as_change_rows,
        columns=[
            "peer",
            "prefix",
            "as_path_change_count",
            "origin_as_change_count",
            "distinct_as_paths",
        ],
    )

    ann_total = int(record_type_counts.get("announcement", 0))
    wd_total = int(record_type_counts.get("withdrawal", 0))
    update_total = ann_total + wd_total

    start_utc = format_utc_iso(sorted_records[0].timestamp) if sorted_records else None
    end_utc = format_utc_iso(sorted_records[-1].timestamp) if sorted_records else None
    duration_sec = (
        float((sorted_records[-1].timestamp - sorted_records[0].timestamp).total_seconds())
        if len(sorted_records) >= 2
        else (0.0 if len(sorted_records) == 1 else None)
    )

    field_availability = {
        f: {
            "observed_count": int(field_observed.get(f, 0)),
            "missing_count": int(field_missing.get(f, 0)),
            "observed_fraction": safe_ratio(int(field_observed.get(f, 0)), total),
        }
        for f in CANONICAL_OPTIONAL_FIELDS
    }

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        "provenance": provenance or {},
        "config": {
            "time_bin_seconds": cfg.time_bin_seconds,
            "burst_zscore_thresholds": list(cfg.burst_zscore_thresholds),
            "burst_abs_thresholds": list(cfg.burst_abs_thresholds),
            "top_n_prefixes": cfg.top_n_prefixes,
            "top_n_peers": cfg.top_n_peers,
        },
        "overview": {
            "total_records": total,
            "update_count": update_total,
            "announcement_count": ann_total,
            "withdrawal_count": wd_total,
            "withdrawal_announcement_ratio": safe_ratio(wd_total, ann_total),
            "record_type_counts": dict(sorted(record_type_counts.items())),
            "source_type_counts": dict(sorted(source_type_counts.items())),
            "collector_counts": dict(sorted(collector_counts.items())),
            "start_utc": start_utc,
            "end_utc": end_utc,
            "duration_seconds": duration_sec,
            "unique_prefix_count": unique_prefix_count,
            "unique_peer_count": len(peer_total),
            "unique_peer_address_count": len(unique_peer_addresses),
            "unique_peer_asn_count": len(unique_peer_asns),
            "updates_per_prefix_mean": safe_ratio(update_total, unique_prefix_count),
        },
        "inter_arrival_time": iat_stats,
        "prefix_recurrence": {
            "unique_prefixes": unique_prefix_count,
            "prefixes_ge_2_records": recurrent_ge2,
            "prefixes_ge_2_fraction": safe_ratio(recurrent_ge2, unique_prefix_count),
            "prefixes_ge_5_records": recurrent_ge5,
            "prefixes_ge_5_fraction": safe_ratio(recurrent_ge5, unique_prefix_count),
            "prefixes_ge_10_records": recurrent_ge10,
            "prefixes_ge_10_fraction": safe_ratio(recurrent_ge10, unique_prefix_count),
            "max_records_per_prefix": int(np.max(prefix_counts_arr)) if prefix_counts_arr.size else None,
            "median_records_per_prefix": float(np.median(prefix_counts_arr))
            if prefix_counts_arr.size
            else None,
        },
        "as_path_changes": {
            "peer_prefix_pairs_with_observed_as_path": len(as_path_unique_sets),
            "peer_prefix_pairs_with_changes": len(as_path_transitions),
            "total_as_path_transitions": total_as_path_transitions,
            "total_origin_as_changes": total_origin_as_changes,
            "transit_only_path_changes": total_as_path_transitions - total_origin_as_changes,
        },
        "observed_bursts": burst_summary,
        "field_availability": field_availability,
    }

    return ExplorationResult(
        summary=summary,
        timeseries_df=ts_df,
        bursts_df=bursts_df,
        top_prefixes_df=top_prefixes_df,
        top_peers_df=top_peers_df,
        as_path_changes_df=as_path_changes_df,
        inter_arrival_seconds=iats,
        prefix_update_counts=prefix_counts_arr,
    )


def export_exploration_report(
    result: ExplorationResult,
    output_dir: Path | str,
    generate_plots: bool = True,
) -> dict[str, Path]:
    """Write JSON summary, CSV tables, and matplotlib plots to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    summary_path = out / "summary.json"
    summary_path.write_text(
        json.dumps(result.summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifacts["summary_json"] = summary_path

    ts_path = out / "timeseries.csv"
    result.timeseries_df.to_csv(ts_path, index=False)
    artifacts["timeseries_csv"] = ts_path

    bursts_path = out / "bursts.csv"
    result.bursts_df.to_csv(bursts_path, index=False)
    artifacts["bursts_csv"] = bursts_path

    top_prefixes_path = out / "top_prefixes.csv"
    result.top_prefixes_df.to_csv(top_prefixes_path, index=False)
    artifacts["top_prefixes_csv"] = top_prefixes_path

    top_peers_path = out / "top_peers.csv"
    result.top_peers_df.to_csv(top_peers_path, index=False)
    artifacts["top_peers_csv"] = top_peers_path

    as_changes_path = out / "as_path_changes.csv"
    result.as_path_changes_df.to_csv(as_changes_path, index=False)
    artifacts["as_path_changes_csv"] = as_changes_path

    if generate_plots:
        plots_dir = out / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        p1 = plots_dir / "updates_timeseries.png"
        _plot_updates_timeseries(result, p1)
        artifacts["plot_updates_timeseries"] = p1

        p2 = plots_dir / "inter_arrival_distribution.png"
        _plot_inter_arrival(result, p2)
        artifacts["plot_inter_arrival"] = p2

        p3 = plots_dir / "prefix_recurrence_and_peers.png"
        _plot_recurrence_and_peers(result, p3)
        artifacts["plot_recurrence_and_peers"] = p3

    return artifacts


def _plot_updates_timeseries(result: ExplorationResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    df = result.timeseries_df
    if not df.empty:
        times = pd.to_datetime(df["bin_start_utc"], utc=True)
        ax.plot(times, df["update_count"], label="Total UPDATE", color="#1f77b4", linewidth=1.6)
        ax.plot(times, df["announcement_count"], label="Announcements (A)", color="#2ca02c", linewidth=1.1, alpha=0.85)
        ax.plot(times, df["withdrawal_count"], label="Withdrawals (W)", color="#d62728", linewidth=1.1, alpha=0.85)

        if not result.bursts_df.empty:
            z_bursts = result.bursts_df[result.bursts_df["threshold_type"] == "robust_zscore"]
            if not z_bursts.empty:
                min_thr = z_bursts["threshold_value"].min()
                subset = z_bursts[z_bursts["threshold_value"] == min_thr]
                b_times = pd.to_datetime(subset["bin_start_utc"], utc=True)
                ax.scatter(
                    b_times,
                    subset["update_count"],
                    color="#ff7f0e",
                    zorder=5,
                    s=36,
                    label=f"Observed burst (robust z >= {min_thr:g}; non-causal)",
                )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        fig.autofmt_xdate()
    else:
        ax.text(0.5, 0.5, "No UPDATE records", ha="center", va="center", transform=ax.transAxes)

    bin_s = result.summary["config"]["time_bin_seconds"]
    ax.set_title(f"BGP UPDATE Rate Over Time (UTC, {bin_s}s bins)")
    ax.set_xlabel("UTC Time")
    ax.set_ylabel("Messages per bin")
    ax.grid(True, linestyle="--", alpha=0.4)
    if not df.empty:
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_inter_arrival(result: ExplorationResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    iats = result.inter_arrival_seconds
    if iats.size > 0:
        positive = iats[iats > 0]
        zero_share = float(np.mean(iats == 0)) * 100.0
        if positive.size > 0:
            bins = min(50, max(10, int(math.sqrt(positive.size))))
            ax.hist(positive, bins=bins, color="#4c78a8", edgecolor="white", alpha=0.85)
            ax.set_yscale("log")
            ax.set_xlabel("Positive Inter-Arrival Time (seconds)")
            ax.set_ylabel("Count (log scale)")
            ax.set_title(f"Positive Inter-Arrival Time Distribution (zero-IAT share: {zero_share:.1f}%)")
        else:
            ax.text(
                0.5,
                0.5,
                f"All {iats.size} inter-arrival times are 0.0 s (1s MRT granularity)",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Inter-Arrival Time Distribution")
    else:
        ax.text(0.5, 0.5, "Insufficient records for inter-arrival analysis", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Inter-Arrival Time Distribution")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_recurrence_and_peers(result: ExplorationResult, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    counts = result.prefix_update_counts
    if counts.size > 0:
        max_c = int(np.max(counts))
        bins = range(1, min(max_c, 30) + 2)
        clipped = np.clip(counts, 1, 30)
        ax1.hist(clipped, bins=bins, align="left", color="#54a24b", edgecolor="white", alpha=0.85)
        ax1.set_yscale("log")
        ax1.set_xlabel("Records per Prefix (clipped at 30)")
        ax1.set_ylabel("Unique Prefixes (log scale)")
        ax1.set_title("Prefix Recurrence Distribution")
    else:
        ax1.text(0.5, 0.5, "No prefix data", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Prefix Recurrence Distribution")
    ax1.grid(True, linestyle="--", alpha=0.4)

    peers_df = result.top_peers_df.head(10)
    if not peers_df.empty:
        y_pos = np.arange(len(peers_df))
        ax2.barh(y_pos, peers_df["total_records"], color="#72b7b2")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(peers_df["peer"], fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Total Records")
        ax2.set_title("Top 10 Peers by Observed Records")
    else:
        ax2.text(0.5, 0.5, "No peer data", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Top 10 Peers by Observed Records")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
