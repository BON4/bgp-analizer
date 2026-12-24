"""Ground-Truth alignment and leak-free group-aware splitting (Phase D).

Strictly enforces AGENTS.md Rule 6:
- Windows belonging to the same incident (`incident_id`) NEVER cross train/validation/test.
- Ground Truth metadata is used ONLY for labels `y` and grouping IDs, NEVER as model features.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Sequence

import pandas as pd

from src.bgp.models import parse_utc_iso
from src.features.extractor import AVAILABILITY_MASK_COLUMNS, NUMERIC_FEATURE_COLUMNS
from src.ingestion.ground_truth import GroundTruthEntry

KNOWN_CLASSES: tuple[str, ...] = (
    "CLIENT_RECONNECT",
    "NORMAL_BACKGROUND",
    "NORMAL_CONVERGENCE",
    "PEER_FAILURE",
    "POLICY_CHANGE",
    "ROUTE_INSTABILITY",
    "TOPOLOGY_CHANGE",
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS


@dataclass(frozen=True)
class GroupSplitResult:
    """Leak-free train / validation / test split with explicit incident and run provenance."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_incidents: tuple[str, ...]
    val_incidents: tuple[str, ...]
    test_incidents: tuple[str, ...]
    train_runs: tuple[str, ...]
    val_runs: tuple[str, ...]
    test_runs: tuple[str, ...]

    def verify_no_leakage(self) -> None:
        tr = set(self.train_incidents)
        va = set(self.val_incidents)
        te = set(self.test_incidents)
        if not tr.isdisjoint(va):
            raise AssertionError(f"Data leakage between train and val incidents: {tr & va}")
        if not tr.isdisjoint(te):
            raise AssertionError(f"Data leakage between train and test incidents: {tr & te}")
        if not va.isdisjoint(te):
            raise AssertionError(f"Data leakage between val and test incidents: {va & te}")


def align_features_with_ground_truth(
    feature_df: pd.DataFrame,
    ground_truth: Sequence[GroundTruthEntry],
    match_tolerance_after_sec: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach Ground Truth labels (`label_class`, `incident_id`, `run_id`) to correlated feature rows.

    Windows that overlap more than one incident are flagged and excluded (`ambiguous_merges`)
    so training/evaluation never trains on corrupted merged windows. Windows outside any
    injection window (e.g., startup/recovery cooldown) are excluded (`unlabeled_windows`).
    """
    gt_bounds = [
        (
            e,
            parse_utc_iso(e.injection_start_utc),
            parse_utc_iso(e.injection_end_utc) + timedelta(seconds=match_tolerance_after_sec),
        )
        for e in ground_truth
    ]

    labeled_rows: list[dict[str, Any]] = []
    unlabeled = 0
    ambiguous = 0

    for _, row in feature_df.iterrows():
        ev_start = parse_utc_iso(str(row["first_record_utc"]))
        ev_end = parse_utc_iso(str(row["last_record_utc"]))
        matches = [
            e
            for e, gt_s, gt_e in gt_bounds
            if ev_start <= gt_e and ev_end >= gt_s
        ]
        if len(matches) == 0:
            unlabeled += 1
            continue
        if len(matches) > 1:
            ambiguous += 1
            continue

        entry = matches[0]
        rec_dict = row.to_dict()
        rec_dict["label_class"] = entry.label_class
        rec_dict["incident_id"] = entry.incident_id
        rec_dict["run_id"] = entry.run_id
        rec_dict["gt_seed"] = entry.seed
        labeled_rows.append(rec_dict)

    aligned = pd.DataFrame(labeled_rows)
    stats = {
        "total_feature_windows": int(len(feature_df)),
        "labeled_windows": int(len(aligned)),
        "unlabeled_windows": unlabeled,
        "ambiguous_merge_windows": ambiguous,
    }
    return aligned, stats


def group_aware_train_val_test_split(
    labeled_df: pd.DataFrame,
    train_runs: Sequence[str] | None = None,
    val_runs: Sequence[str] | None = None,
    test_runs: Sequence[str] | None = None,
) -> GroupSplitResult:
    """Split labeled known-class dataset by independent runs (`run_id`) with zero incident leakage.

    If `train_runs`/`val_runs`/`test_runs` are omitted, deterministically partitions sorted unique
    `run_id` values: ~50% train, ~25% val, ~25% test (for 6 rounds: 3 train, 1 val, 2 test;
    for 4 rounds: 2 train, 1 val, 1 test).
    """
    df = labeled_df[labeled_df["label_class"] != "UNKNOWN"].copy()
    unique_runs = sorted(df["run_id"].unique().tolist())

    if train_runs is None or val_runs is None or test_runs is None:
        n = len(unique_runs)
        if n < 3:
            raise ValueError(
                f"Need at least 3 independent run_id groups for train/val/test split, got {n}: {unique_runs}"
            )
        if n == 3:
            tr_r, va_r, te_r = unique_runs[:1], unique_runs[1:2], unique_runs[2:]
        elif n == 4:
            tr_r, va_r, te_r = unique_runs[:2], unique_runs[2:3], unique_runs[3:]
        elif n == 5:
            tr_r, va_r, te_r = unique_runs[:3], unique_runs[3:4], unique_runs[4:]
        else:
            n_val = max(1, n // 5)
            n_test = max(2, n // 3)
            n_train = n - n_val - n_test
            tr_r = unique_runs[:n_train]
            va_r = unique_runs[n_train : n_train + n_val]
            te_r = unique_runs[n_train + n_val :]
    else:
        tr_r = list(train_runs)
        va_r = list(val_runs)
        te_r = list(test_runs)

    train_df = df[df["run_id"].isin(tr_r)].reset_index(drop=True)
    val_df = df[df["run_id"].isin(va_r)].reset_index(drop=True)
    test_df = df[df["run_id"].isin(te_r)].reset_index(drop=True)

    result = GroupSplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_incidents=tuple(sorted(train_df["incident_id"].unique().tolist())),
        val_incidents=tuple(sorted(val_df["incident_id"].unique().tolist())),
        test_incidents=tuple(sorted(test_df["incident_id"].unique().tolist())),
        train_runs=tuple(tr_r),
        val_runs=tuple(va_r),
        test_runs=tuple(te_r),
    )
    result.verify_no_leakage()
    return result


def build_leave_one_run_out_splits(
    labeled_df: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Generate deterministic Leave-One-Run-Out (LORO) group-aware CV splits across independent runs."""
    df = labeled_df[labeled_df["label_class"] != "UNKNOWN"].copy()
    runs = sorted(df["run_id"].unique().tolist())
    splits: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for held_out in runs:
        tr = df[df["run_id"] != held_out].reset_index(drop=True)
        te = df[df["run_id"] == held_out].reset_index(drop=True)
        assert set(tr["incident_id"]).isdisjoint(set(te["incident_id"]))
        splits.append((held_out, tr, te))
    return splits


def extract_X_y(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return strictly clean feature matrix X (float64 with NaN preserved) and label series y."""
    forbidden = {"label_class", "incident_id", "run_id", "gt_seed", "event_id"}
    leak = forbidden & set(feature_columns)
    if leak:
        raise ValueError(f"Forbidden Ground Truth / ID columns in feature_columns: {leak}")
    X = df[list(feature_columns)].astype("float64").copy()
    y = df["label_class"].astype(str).copy()
    return X, y


def extract_availability_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return boolean availability mask DataFrame aligned with df."""
    cols = [c for c in AVAILABILITY_MASK_COLUMNS if c in df.columns]
    return df[cols].astype(bool).copy()
