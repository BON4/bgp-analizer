"""Classification models for Phase D (Experiment E3):
1. ThresholdBaseline (intensity-only rules)
2. StructuralRuleBaseline (domain structural rules, observability-aware)
3. RandomForestBaseline (scikit-learn RandomForest with missingness indicators)
4. GBDTModel (LightGBM with native NaN support for BMP/MRT observability)

All models share a uniform fit / predict / predict_proba interface so they can be
evaluated on identical group-aware splits.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.classification.dataset import KNOWN_CLASSES, MODEL_FEATURE_COLUMNS


def _is_present(val: Any) -> bool:
    if val is None:
        return False
    try:
        return not bool(np.isnan(val))
    except TypeError:
        return True


class ThresholdBaseline:
    """Simple intensity-only threshold baseline (SPEC.md / RQ2).

    Uses ONLY UPDATE intensity (`update_count` and `withdrawal_count`) to demonstrate
    the limitation of pure volume thresholds when different root causes produce similar
    UPDATE counts.
    """

    name = "threshold_baseline"
    is_calibrated = False

    def __init__(self, classes: Sequence[str] = KNOWN_CLASSES) -> None:
        self.classes_ = np.array(sorted(classes))
        self._class_medians: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ThresholdBaseline":
        present = sorted(set(y.tolist()))
        self.classes_ = np.array(present)
        self._class_medians = {}
        for cls in present:
            sub = X[y == cls]
            med_u = float(np.nanmedian(sub["update_count"])) if len(sub) else 0.0
            med_w = float(np.nanmedian(sub["withdrawal_count"])) if len(sub) else 0.0
            self._class_medians[cls] = (med_u, med_w)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        k = len(self.classes_)
        probs = np.zeros((n, k), dtype=float)
        u_vals = X["update_count"].fillna(0.0).to_numpy(dtype=float)
        w_vals = X["withdrawal_count"].fillna(0.0).to_numpy(dtype=float)

        for i in range(n):
            dists = np.zeros(k, dtype=float)
            for j, cls in enumerate(self.classes_):
                mu, mw = self._class_medians[cls]
                # Normalized L1 distance in log1p volume space
                d = abs(np.log1p(u_vals[i]) - np.log1p(mu)) + abs(np.log1p(w_vals[i]) - np.log1p(mw))
                dists[j] = d
            # Soft inverse-distance score (uncalibrated)
            logits = -2.0 * dists
            logits -= np.max(logits)
            exps = np.exp(logits)
            probs[i] = exps / np.sum(exps)
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class StructuralRuleBaseline:
    """Observability-aware structural rule-based baseline (SPEC.md / RQ2).

    Distinguishes BGP root causes using domain-informed structural rules:
    - Direct peer-state transitions (`peer_down_count`, `peer_up_count`) ONLY when observed (not NaN)
    - Policy attribute changes (`med_change_count`, `community_change_count`, `as_path_change_count`)
    - Route oscillation (`prefix_recurrence`, `prefix_overlap_ann_wd`, `updates_per_prefix`)
    - Background vs convergence volume/prefix structure
    """

    name = "structural_rule_baseline"
    is_calibrated = False

    def __init__(self, classes: Sequence[str] = KNOWN_CLASSES) -> None:
        self.classes_ = np.array(sorted(classes))
        self._bg_max_updates = 4.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "StructuralRuleBaseline":
        present = sorted(set(y.tolist()))
        self.classes_ = np.array(present)
        bg = X[y == "NORMAL_BACKGROUND"]
        if len(bg) > 0:
            self._bg_max_updates = float(np.nanpercentile(bg["update_count"], 95))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        k = len(self.classes_)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        probs = np.full((n, k), 0.02, dtype=float)

        for i in range(n):
            row = X.iloc[i]
            upd = float(row.get("update_count", 0.0) or 0.0)
            ann = float(row.get("announcement_count", 0.0) or 0.0)
            wd = float(row.get("withdrawal_count", 0.0) or 0.0)
            upfx = float(row.get("unique_prefix_count", 0.0) or 0.0)
            upp = float(row.get("updates_per_prefix", 0.0)) if _is_present(row.get("updates_per_prefix")) else 0.0
            rec = float(row.get("prefix_recurrence", 0.0)) if _is_present(row.get("prefix_recurrence")) else 0.0
            j_aw = float(row.get("prefix_overlap_ann_wd", 0.0)) if _is_present(row.get("prefix_overlap_ann_wd")) else 0.0
            as_ch = float(row.get("as_path_change_count", 0.0)) if _is_present(row.get("as_path_change_count")) else 0.0
            med_ch = float(row.get("med_change_count", 0.0)) if _is_present(row.get("med_change_count")) else 0.0
            comm_ch = float(row.get("community_change_count", 0.0)) if _is_present(row.get("community_change_count")) else 0.0
            med_frac = float(row.get("med_present_fraction", 0.0)) if _is_present(row.get("med_present_fraction")) else 0.0
            comm_frac = float(row.get("community_present_fraction", 0.0)) if _is_present(row.get("community_present_fraction")) else 0.0
            as_len = float(row.get("as_path_length_mean", 0.0)) if _is_present(row.get("as_path_length_mean")) else 0.0
            as_len_delta = float(row.get("as_path_length_delta_prev_window", 0.0)) if _is_present(row.get("as_path_length_delta_prev_window")) else 0.0

            p_down = float(row["peer_down_count"]) if _is_present(row.get("peer_down_count")) else None
            p_up = float(row["peer_up_count"]) if _is_present(row.get("peer_up_count")) else None

            pred_cls: str
            conf = 0.85

            # 1. Peer-state driven classes (only when peer_state is genuinely observed in BMP!)
            if p_down is not None and p_down >= 1.0:
                if (p_up is not None and p_up >= 1.0) or ann >= 2.0:
                    pred_cls = "CLIENT_RECONNECT"
                else:
                    pred_cls = "PEER_FAILURE"
                conf = 0.90
            elif p_up is not None and p_up >= 1.0:
                pred_cls = "CLIENT_RECONNECT"
                conf = 0.82
            # 2. Policy change: attribute presence/shifts (MED / community) without withdrawals
            elif (med_ch >= 1.0 or comm_ch >= 1.0 or med_frac >= 0.5 or comm_frac >= 0.5) and wd == 0.0:
                pred_cls = "POLICY_CHANGE"
                conf = 0.88
            # 3. Route instability: repeated A/W oscillations on overlapping prefixes
            elif wd >= 2.0 and ann >= 2.0 and (j_aw >= 0.5 or upp >= 4.0) and rec >= 0.5:
                pred_cls = "ROUTE_INSTABILITY"
                conf = 0.87
            # 4. Topology change: path reroute (longer AS_PATH / positive delta without policy attributes)
            elif wd == 0.0 and (as_ch >= 1.0 or as_len_delta >= 0.5 or as_len >= 4.5) and med_frac < 0.5 and comm_frac < 0.5 and float(row.get("unique_peer_count", 2.0) or 2.0) <= 1.0:
                pred_cls = "TOPOLOGY_CHANGE"
                conf = 0.80
            # 5. Pure withdrawal burst without peer-down (remote topology loss)
            elif wd >= 3.0 and ann == 0.0:
                pred_cls = "TOPOLOGY_CHANGE"
                conf = 0.75
            # 6. Low-volume background
            elif upd <= max(self._bg_max_updates, 4.0) and upfx <= 2.0:
                pred_cls = "NORMAL_BACKGROUND"
                conf = 0.82
            # 7. Clean one-shot convergence
            else:
                pred_cls = "NORMAL_CONVERGENCE"
                conf = 0.78

            if pred_cls in cls_to_idx:
                rem = (1.0 - conf) / max(k - 1, 1)
                probs[i, :] = rem
                probs[i, cls_to_idx[pred_cls]] = conf
            else:
                probs[i, :] = 1.0 / k

        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class RandomForestBaseline:
    """Random Forest baseline with median imputation + missingness indicator."""

    name = "random_forest"
    is_calibrated = False

    def __init__(self, seed: int = 42, n_estimators: int = 200) -> None:
        self.seed = seed
        self.n_estimators = n_estimators
        self.pipeline: Optional[Pipeline] = None
        self.classes_: np.ndarray = np.array([])
        self.feature_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestBaseline":
        self.feature_columns_ = list(X.columns)
        # Drop columns that are 100% NaN in train for SimpleImputer stability
        self._non_all_nan_cols = [c for c in self.feature_columns_ if not X[c].isna().all()]
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        random_state=self.seed,
                        class_weight="balanced",
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X[self._non_all_nan_cols], y)
        self.classes_ = np.array(self.pipeline.named_steps["rf"].classes_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.pipeline is not None
        return self.pipeline.predict_proba(X[self._non_all_nan_cols])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class GBDTModel:
    """Primary POC GBDT classifier using LightGBM with native NaN handling (ADR-010)."""

    name = "gbdt_lightgbm"
    is_calibrated = False

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 2,
        colsample_bytree: float = 1.0,
        subsample: float = 1.0,
    ) -> None:
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.model: Optional[lgb.LGBMClassifier] = None
        self.classes_: np.ndarray = np.array([])
        self.feature_columns_: list[str] = list(MODEL_FEATURE_COLUMNS)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBDTModel":
        self.feature_columns_ = list(X.columns)
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            min_split_gain=0.0,
            colsample_bytree=self.colsample_bytree,
            subsample=self.subsample,
            subsample_freq=1 if self.subsample < 1.0 else 0,
            class_weight="balanced",
            random_state=self.seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(X[self.feature_columns_], y)
        self.classes_ = np.array(self.model.classes_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.predict_proba(X[self.feature_columns_]), dtype=float)

    def predict_raw_margins(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.predict(X[self.feature_columns_], raw_score=True), dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
