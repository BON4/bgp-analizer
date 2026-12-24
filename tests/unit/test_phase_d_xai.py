"""Unit and integration tests for Phase D: group-aware splits, baselines, GBDT, calibration, and Observability-Aware TreeSHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.classification.calibration import (
    TemperatureScaler,
    apply_unknown_threshold,
    expected_calibration_error,
    multiclass_brier_score,
    tune_unknown_threshold,
)
from src.classification.dataset import (
    KNOWN_CLASSES,
    MODEL_FEATURE_COLUMNS,
    extract_X_y,
    group_aware_train_val_test_split,
)
from src.classification.models import (
    GBDTModel,
    RandomForestBaseline,
    StructuralRuleBaseline,
    ThresholdBaseline,
)
from src.classification.xai import (
    ObservabilityAwareTreeSHAP,
    PEER_STATE_FEATURES,
    audit_mrt_observability_soundness,
    evaluate_faithfulness,
    evaluate_stability,
)


def _make_synthetic_bmp_dataset(num_runs: int = 5, seed: int = 42) -> pd.DataFrame:
    """Create a structured synthetic BMP feature dataset strictly for unit testing ML/XAI code."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(num_runs):
        run_id = f"run_{r}"
        for cls in KNOWN_CLASSES:
            inc_id = f"{run_id}_{cls}"
            # 2 windows per incident to test group-aware no-leakage splitting
            for w in range(2):
                row = {c: 0.0 for c in MODEL_FEATURE_COLUMNS}
                row.update(
                    {
                        "event_id": f"evt_{inc_id}_{w}",
                        "source_type": "bmp",
                        "aggregation_wait_seconds": 2.0,
                        "feature_extraction_latency_ms": 0.2,
                        "avail_peer_state": True,
                        "avail_as_path": True,
                        "avail_next_hop": True,
                        "avail_prefix": True,
                        "avail_med": True,
                        "avail_communities": True,
                        "avail_prev_window_overlap": True,
                        "label_class": cls,
                        "incident_id": inc_id,
                        "run_id": run_id,
                    }
                )
                if cls == "PEER_FAILURE":
                    row["peer_down_count"] = 1.0
                    row["peer_state_change_count"] = 1.0
                    row["withdrawal_count"] = 6.0 + rng.integers(0, 3)
                    row["update_count"] = row["withdrawal_count"]
                    row["as_path_change_count"] = np.nan
                    row["avail_as_path"] = False
                elif cls == "CLIENT_RECONNECT":
                    row["peer_down_count"] = 1.0
                    row["peer_up_count"] = 1.0
                    row["peer_state_change_count"] = 2.0
                    row["withdrawal_count"] = 6.0
                    row["announcement_count"] = 6.0
                    row["update_count"] = 12.0
                    row["prefix_overlap_ann_wd"] = 1.0
                elif cls == "ROUTE_INSTABILITY":
                    row["announcement_count"] = 24.0 + rng.integers(0, 6)
                    row["withdrawal_count"] = 16.0 + rng.integers(0, 4)
                    row["update_count"] = row["announcement_count"] + row["withdrawal_count"]
                    row["unique_prefix_count"] = 8.0
                    row["updates_per_prefix"] = row["update_count"] / 8.0
                    row["prefix_recurrence"] = 1.0
                    row["prefix_overlap_ann_wd"] = 1.0
                elif cls == "POLICY_CHANGE":
                    row["announcement_count"] = 12.0
                    row["update_count"] = 12.0
                    row["unique_prefix_count"] = 6.0
                    row["med_change_count"] = 6.0
                    row["community_change_count"] = 6.0
                    row["as_path_change_count"] = 6.0
                    row["as_path_length_mean"] = 4.5
                elif cls == "TOPOLOGY_CHANGE":
                    row["announcement_count"] = 12.0
                    row["update_count"] = 12.0
                    row["unique_prefix_count"] = 6.0
                    row["as_path_change_count"] = 6.0
                    row["as_path_length_mean"] = 4.5
                    row["med_change_count"] = 0.0
                    row["community_change_count"] = 0.0
                elif cls == "NORMAL_CONVERGENCE":
                    row["announcement_count"] = 16.0
                    row["update_count"] = 16.0
                    row["unique_prefix_count"] = 8.0
                    row["updates_per_prefix"] = 2.0
                    row["as_path_length_mean"] = 3.0
                elif cls == "NORMAL_BACKGROUND":
                    row["announcement_count"] = 2.0
                    row["update_count"] = 2.0
                    row["unique_prefix_count"] = 1.0
                    row["updates_per_prefix"] = 2.0
                    row["as_path_length_mean"] = 3.0
                rows.append(row)
    return pd.DataFrame(rows)


def test_group_aware_split_prevents_incident_leakage() -> None:
    df = _make_synthetic_bmp_dataset(num_runs=5)
    split = group_aware_train_val_test_split(df)
    split.verify_no_leakage()
    assert len(split.train_runs) == 3
    assert len(split.val_runs) == 1
    assert len(split.test_runs) == 1
    # Forbidden columns rejected in extract_X_y
    with pytest.raises(ValueError, match="Forbidden"):
        extract_X_y(split.train_df, feature_columns=("update_count", "label_class"))


def test_all_models_calibration_and_observability_aware_treeshaP() -> None:
    df = _make_synthetic_bmp_dataset(num_runs=5, seed=7)
    split = group_aware_train_val_test_split(df)
    X_train, y_train = extract_X_y(split.train_df)
    X_val, y_val = extract_X_y(split.val_df)
    X_test, y_test = extract_X_y(split.test_df)

    for model in (
        ThresholdBaseline(),
        StructuralRuleBaseline(),
        RandomForestBaseline(seed=42, n_estimators=50),
        GBDTModel(seed=42, n_estimators=60),
    ):
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        preds = model.predict(X_test)
        assert probs.shape == (len(X_test), len(model.classes_))
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)
        assert len(preds) == len(X_test)

    gbdt = GBDTModel(seed=42, n_estimators=60).fit(X_train, y_train)
    val_probs = gbdt.predict_proba(X_val)
    cal = TemperatureScaler().fit(val_probs, y_val.tolist(), list(gbdt.classes_))
    cal_val_probs = cal.transform(val_probs)
    assert expected_calibration_error(y_val.tolist(), cal_val_probs, list(gbdt.classes_)) >= 0.0
    assert multiclass_brier_score(y_val.tolist(), cal_val_probs, list(gbdt.classes_)) >= 0.0

    unk = tune_unknown_threshold(cal_val_probs, y_val.tolist(), list(gbdt.classes_))
    labels, max_p = apply_unknown_threshold(cal.transform(gbdt.predict_proba(X_test)), list(gbdt.classes_), unk.threshold)
    assert len(labels) == len(X_test)
    assert np.all((max_p >= 0.0) & (max_p <= 1.0))

    # Observability-Aware TreeSHAP on BMP test set
    xai = ObservabilityAwareTreeSHAP(gbdt, calibrator=cal, unknown_threshold=unk.threshold)
    bmp_cards = xai.explain_batch(X_test, split.test_df, top_k=3)
    assert len(bmp_cards) == len(X_test)
    assert all(c.latency["within_5s_budget"] for c in bmp_cards)
    assert all(c.is_calibrated for c in bmp_cards)

    # Faithfulness & Stability (E9)
    faith = evaluate_faithfulness(gbdt, cal, xai, X_test, k_values=(1, 2, 3), seed=42)
    assert faith["sample_count"] == len(X_test)
    assert faith["comprehensiveness_shap"]["k=3"] >= faith["comprehensiveness_random_baseline"]["k=3"] - 0.1

    stab = evaluate_stability(X_train, y_train, X_test, seeds=(11, 22, 33), top_k=3)
    assert stab["top_k_jaccard_mean"] is not None
    assert stab["top_k_jaccard_mean"] > 0.3

    # CRITICAL ADR-006 TEST: Simulate MRT windows with peer_state=NaN and avail_peer_state=False.
    # Observability-Aware TreeSHAP MUST NEVER cite peer_state features in top_factors!
    mrt_meta = split.test_df.copy()
    mrt_meta["source_type"] = "mrt"
    mrt_meta["avail_peer_state"] = False
    X_mrt = X_test.copy()
    for pf in PEER_STATE_FEATURES:
        X_mrt[pf] = np.nan

    mrt_cards = xai.explain_batch(X_mrt, mrt_meta, top_k=5)
    audit = audit_mrt_observability_soundness(mrt_cards)
    assert audit["mrt_cards_audited"] == len(X_mrt)
    assert audit["peer_state_violations"] == 0
    assert audit["observability_soundness_rate"] == 1.0
    assert all("MRT" in c.summary_text for c in mrt_cards)
