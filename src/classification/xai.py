"""Observability-Aware TreeSHAP, Incident Cards, and XAI Faithfulness/Stability Evaluation (ADR-006, E9).

Key scientific properties:
1. Uses exact TreeSHAP (`shap.TreeExplainer`) on LightGBM GBDT within a <= 5s budget (ADR-005).
2. Enforces Observability-Aware filtering: features whose `avail_*` mask is False (e.g.,
   `peer_state_change_count`, `peer_down_count`, `peer_up_count` in public MRT streams) are
   NEVER presented as observed causal factors in `IncidentCard.top_factors`; instead, their
   unavailability is explicitly disclosed in `observability_notes` together with `unobserved_shap_mass`.
3. Evaluates quantitative XAI quality (Experiment E9):
   - Faithfulness: Comprehensiveness, Sufficiency, Deletion AUC (vs random feature masking baseline)
   - Stability: Multi-seed Top-k Jaccard similarity and Spearman rank correlation
   - Observability soundness: verifies 0% invalid peer-state claims on MRT records
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap

from src.classification.calibration import TemperatureScaler
from src.classification.models import GBDTModel

# Mapping from feature name -> availability column gating whether the feature is genuinely observed
FEATURE_AVAILABILITY_GATE: dict[str, str] = {
    "peer_state_change_count": "avail_peer_state",
    "peer_down_count": "avail_peer_state",
    "peer_up_count": "avail_peer_state",
    "as_path_change_count": "avail_as_path",
    "as_path_length_mean": "avail_as_path",
    "as_path_length_std": "avail_as_path",
    "as_path_length_delta_prev_window": "avail_as_path",
    "origin_as_change_count": "avail_as_path",
    "next_hop_change_count": "avail_next_hop",
    "med_change_count": "avail_med",
    "community_change_count": "avail_communities",
    "prefix_overlap_prev_window": "avail_prev_window_overlap",
}

PEER_STATE_FEATURES: frozenset[str] = frozenset(
    {"peer_state_change_count", "peer_down_count", "peer_up_count"}
)

FEATURE_LABELS_RU: dict[str, str] = {
    "update_count": "число BGP UPDATE",
    "announcement_count": "число анонсов (A)",
    "withdrawal_count": "число отзывов (W)",
    "withdrawal_announcement_ratio": "отношение W/A",
    "announcement_fraction": "доля анонсов",
    "withdrawal_fraction": "доля отзывов",
    "unique_prefix_count": "число уникальных префиксов",
    "unique_peer_count": "число уникальных пиров",
    "updates_per_prefix": "UPDATE на префикс",
    "prefix_recurrence": "повторяемость префиксов",
    "prefix_recurrence_count": "число повторяющихся префиксов",
    "max_updates_per_prefix": "макс. UPDATE на один префикс",
    "window_duration_seconds": "длительность окна (с)",
    "burst_duration": "длительность всплеска (с)",
    "burst_count": "число под-всплесков",
    "update_rate_per_sec": "интенсивность UPDATE/с",
    "inter_arrival_mean": "средний inter-arrival (с)",
    "inter_arrival_std": "разброс inter-arrival (с)",
    "prefix_overlap_ann_wd": "индекс Жаккара A/W (J)",
    "prefix_overlap_prev_window": "индекс Жаккара с прошлым окном",
    "as_path_change_count": "число изменений AS_PATH",
    "as_path_length_mean": "средняя длина AS_PATH",
    "as_path_length_std": "разброс длины AS_PATH",
    "as_path_length_delta_prev_window": "изменение длины AS_PATH к прошлому окну",
    "origin_as_change_count": "число смен Origin AS",
    "next_hop_change_count": "число смен NEXT_HOP",
    "med_change_count": "число изменений MED",
    "med_present_fraction": "доля анонсов с атрибутом MED",
    "community_change_count": "число изменений BGP Communities",
    "community_present_fraction": "доля анонсов с BGP Communities",
    "peer_state_change_count": "число смен состояния BMP-пира",
    "peer_down_count": "число BMP Peer Down",
    "peer_up_count": "число BMP Peer Up",
}


@dataclass(frozen=True)
class SHAPFactor:
    """One observable contributing factor inside an IncidentCard."""

    feature: str
    value: Optional[float]
    shap_value: float
    direction: str  # "supports" or "opposes"
    description: str


@dataclass(frozen=True)
class IncidentCard:
    """Structured XAI explanation card for a correlated BGP event (ADR-006, ADR-007)."""

    event_id: str
    source_type: str
    predicted_class: str
    raw_top_class: str
    probability: float
    is_calibrated: bool
    unknown_threshold: float
    base_value: float
    top_factors: list[SHAPFactor]
    unobserved_features: list[str]
    unobserved_shap_mass: float
    observability_notes: list[str]
    summary_text: str
    latency: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "source_type": self.source_type,
            "predicted_class": self.predicted_class,
            "raw_top_class": self.raw_top_class,
            "probability": self.probability,
            "is_calibrated": self.is_calibrated,
            "unknown_threshold": self.unknown_threshold,
            "base_value": self.base_value,
            "top_factors": [asdict(f) for f in self.top_factors],
            "unobserved_features": list(self.unobserved_features),
            "unobserved_shap_mass": self.unobserved_shap_mass,
            "observability_notes": list(self.observability_notes),
            "summary_text": self.summary_text,
            "latency": dict(self.latency),
        }


def _extract_shap_matrix(explainer: shap.TreeExplainer, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return standardized SHAP array of shape (n_samples, n_features, n_classes) and expected_values (n_classes,)."""
    raw_vals = explainer.shap_values(X)
    if isinstance(raw_vals, list):
        # Older shap returns list[n_classes] of (n_samples, n_features)
        arr = np.stack([np.asarray(v, dtype=float) for v in raw_vals], axis=-1)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]

    exp_vals = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    return arr, exp_vals


def _describe_factor(feature: str, value: Optional[float], shap_val: float, source_type: str) -> str:
    label = FEATURE_LABELS_RU.get(feature, feature)
    sign = "+" if shap_val >= 0 else ""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        val_str = "unavailable"
    elif abs(value - round(value)) < 1e-6:
        val_str = str(int(round(value)))
    else:
        val_str = f"{value:.2f}"

    if feature == "peer_down_count" and source_type == "bmp" and value is not None and value == 0:
        return f"отсутствие падения BMP-сессии (peer_down=0, {sign}{shap_val:.2f})"
    if feature == "peer_down_count" and source_type == "bmp" and value is not None and value >= 1:
        return f"зафиксировано падение BMP-сессии (peer_down={val_str}, {sign}{shap_val:.2f})"
    if feature == "peer_up_count" and source_type == "bmp" and value is not None and value >= 1:
        return f"зафиксировано переподключение BMP-сессии (peer_up={val_str}, {sign}{shap_val:.2f})"
    return f"{label}={val_str} ({sign}{shap_val:.2f})"


class ObservabilityAwareTreeSHAP:
    """TreeSHAP explainer that respects BMP vs MRT feature availability masks."""

    def __init__(
        self,
        gbdt_model: GBDTModel,
        calibrator: Optional[TemperatureScaler] = None,
        unknown_threshold: float = 0.5,
    ) -> None:
        if gbdt_model.model is None:
            raise ValueError("GBDTModel must be fitted before creating ObservabilityAwareTreeSHAP")
        self.gbdt = gbdt_model
        self.calibrator = calibrator
        self.unknown_threshold = float(unknown_threshold)
        self.explainer = shap.TreeExplainer(gbdt_model.model)
        self.feature_names = list(gbdt_model.feature_columns_)
        self.classes = list(gbdt_model.classes_)

    def explain_batch(
        self,
        X: pd.DataFrame,
        metadata_df: pd.DataFrame,
        top_k: int = 3,
    ) -> list[IncidentCard]:
        """Predict, calibrate, compute TreeSHAP, and build observability-aware IncidentCards."""
        t_inf0 = time.perf_counter()
        raw_probs = self.gbdt.predict_proba(X)
        is_cal = bool(self.calibrator is not None and self.calibrator.is_fitted_)
        probs = self.calibrator.transform(raw_probs) if is_cal else raw_probs
        inf_ms_total = (time.perf_counter() - t_inf0) * 1000.0
        inf_ms_per_event = inf_ms_total / max(len(X), 1)

        t_exp0 = time.perf_counter()
        shap_cube, expected_vals = _extract_shap_matrix(self.explainer, X[self.feature_names])
        exp_ms_total = (time.perf_counter() - t_exp0) * 1000.0
        exp_ms_per_event = exp_ms_total / max(len(X), 1)

        cards: list[IncidentCard] = []
        for idx in range(len(X)):
            meta = metadata_df.iloc[idx]
            row = X[self.feature_names].iloc[idx]
            source_type = str(meta.get("source_type", "unknown"))
            event_id = str(meta.get("event_id", f"row_{idx}"))

            top_cls_idx = int(np.argmax(probs[idx]))
            top_prob = float(probs[idx, top_cls_idx])
            raw_top_class = self.classes[top_cls_idx]
            predicted_class = raw_top_class if top_prob >= self.unknown_threshold else "UNKNOWN"

            shap_vec = shap_cube[idx, :, top_cls_idx]
            base_val = float(expected_vals[top_cls_idx]) if top_cls_idx < len(expected_vals) else 0.0

            observable_factors: list[SHAPFactor] = []
            unobserved_feats: list[str] = []
            unobserved_shap_mass = 0.0

            for f_idx, fname in enumerate(self.feature_names):
                sval = float(shap_vec[f_idx])
                raw_val = row.iloc[f_idx]
                val_missing = raw_val is None or (isinstance(raw_val, (float, np.floating)) and np.isnan(raw_val))

                gate_col = FEATURE_AVAILABILITY_GATE.get(fname)
                gate_available = True
                if gate_col is not None and gate_col in meta:
                    gate_available = bool(meta[gate_col])
                # Extra defense-in-depth: MRT NEVER observes local peer_state
                if source_type == "mrt" and fname in PEER_STATE_FEATURES:
                    gate_available = False

                if not gate_available or val_missing:
                    unobserved_feats.append(fname)
                    unobserved_shap_mass += abs(sval)
                    continue

                fval = float(raw_val)
                observable_factors.append(
                    SHAPFactor(
                        feature=fname,
                        value=fval,
                        shap_value=round(sval, 5),
                        direction="supports" if sval >= 0 else "opposes",
                        description=_describe_factor(fname, fval, sval, source_type),
                    )
                )

            observable_factors.sort(key=lambda f: (-abs(f.shap_value), f.feature))
            top_factors = observable_factors[:top_k]

            obs_notes: list[str] = []
            if source_type == "mrt":
                obs_notes.append(
                    "Источник MRT (RIPE RIS/RouteViews): поле peer_state недоступно и исключено из наблюдаемых факторов; "
                    "отсутствие peer-down не доказывает стабильность удалённых BGP-сессий. "
                    "Публичным событиям не назначается подтверждённая причинная метка Ground Truth."
                )
            elif any(f in PEER_STATE_FEATURES for f in unobserved_feats):
                obs_notes.append("Состояние peer_state недоступно в данном окне и исключено из наблюдаемых факторов.")

            if unobserved_feats:
                obs_notes.append(
                    f"Недоступные признаки ({len(unobserved_feats)}): {', '.join(sorted(unobserved_feats))} "
                    f"(суммарный |SHAP| по пропускам: {unobserved_shap_mass:.3f})."
                )

            cal_label = "калибр." if is_cal else "некалибр."
            factors_str = "; ".join(f.description for f in top_factors) if top_factors else "нет наблюдаемых факторов"
            if source_type == "mrt":
                summary = (
                    f"[MRT — без подтверждённого GT] Предположительный паттерн: {predicted_class} "
                    f"({top_prob * 100:.1f}%, {cal_label}). Наблюдаемые факторы: {factors_str}."
                )
            else:
                summary = (
                    f"Класс: {predicted_class} ({top_prob * 100:.1f}%, {cal_label}). "
                    f"Главные факторы: {factors_str}."
                )

            agg_wait = float(meta["aggregation_wait_seconds"]) if "aggregation_wait_seconds" in meta and pd.notna(meta["aggregation_wait_seconds"]) else None
            feat_ms = float(meta["feature_extraction_latency_ms"]) if "feature_extraction_latency_ms" in meta and pd.notna(meta["feature_extraction_latency_ms"]) else 0.0
            total_proc_ms = feat_ms + inf_ms_per_event + exp_ms_per_event

            cards.append(
                IncidentCard(
                    event_id=event_id,
                    source_type=source_type,
                    predicted_class=predicted_class,
                    raw_top_class=raw_top_class,
                    probability=round(top_prob, 6),
                    is_calibrated=is_cal,
                    unknown_threshold=self.unknown_threshold,
                    base_value=round(base_val, 6),
                    top_factors=top_factors,
                    unobserved_features=sorted(unobserved_feats),
                    unobserved_shap_mass=round(unobserved_shap_mass, 5),
                    observability_notes=obs_notes,
                    summary_text=summary,
                    latency={
                        "aggregation_wait_seconds": agg_wait,
                        "feature_extraction_ms": round(feat_ms, 4),
                        "inference_and_calibration_ms": round(inf_ms_per_event, 4),
                        "explanation_ms": round(exp_ms_per_event, 4),
                        "total_processing_ms": round(total_proc_ms, 4),
                        "within_5s_budget": bool(total_proc_ms <= 5000.0),
                    },
                )
            )
        return cards


def evaluate_faithfulness(
    gbdt_model: GBDTModel,
    calibrator: Optional[TemperatureScaler],
    explainer: ObservabilityAwareTreeSHAP,
    X_test: pd.DataFrame,
    k_values: Sequence[int] = (1, 2, 3, 5),
    seed: int = 42,
) -> dict[str, Any]:
    """Quantitatively evaluate TreeSHAP faithfulness via feature perturbation (Experiment E9).

    Metrics:
    - Comprehensiveness(k) = mean[P(y_hat | x) - P(y_hat | x with top-k SHAP features masked to NaN)] (higher is better)
    - Random Comprehensiveness(k) = same with k random features masked to NaN (baseline)
    - Sufficiency(k) = mean[P(y_hat | x) - P(y_hat | x with ONLY top-k SHAP features kept)] (lower is better)
    - Deletion AUC = normalized area under probability curve when deleting top-1..max_k SHAP features vs random
    """
    if len(X_test) == 0:
        return {"sample_count": 0}

    rng = np.random.default_rng(seed)
    feat_names = list(gbdt_model.feature_columns_)
    X_clean = X_test[feat_names].reset_index(drop=True)
    n_samples, n_feats = X_clean.shape

    def _predict(df: pd.DataFrame) -> np.ndarray:
        raw = gbdt_model.predict_proba(df)
        return calibrator.transform(raw) if (calibrator is not None and calibrator.is_fitted_) else raw

    base_probs = _predict(X_clean)
    pred_idx = np.argmax(base_probs, axis=1)
    p_orig = base_probs[np.arange(n_samples), pred_idx]

    shap_cube, _ = _extract_shap_matrix(explainer.explainer, X_clean)
    # Order features by descending |SHAP| for each sample's predicted class
    shap_rankings = np.zeros((n_samples, n_feats), dtype=int)
    for i in range(n_samples):
        s_vec = shap_cube[i, :, pred_idx[i]]
        shap_rankings[i] = np.argsort(-np.abs(s_vec))

    max_k = min(max(k_values), n_feats)
    shap_del_curve = [float(np.mean(p_orig))]
    rand_del_curve = [float(np.mean(p_orig))]

    comp_by_k: dict[str, float] = {}
    rand_comp_by_k: dict[str, float] = {}
    suff_by_k: dict[str, float] = {}

    for k in range(1, max_k + 1):
        X_del_shap = X_clean.copy()
        X_del_rand = X_clean.copy()
        X_keep_shap = pd.DataFrame(np.nan, index=X_clean.index, columns=feat_names)

        for i in range(n_samples):
            top_cols = [feat_names[j] for j in shap_rankings[i, :k]]
            rand_cols = [feat_names[j] for j in rng.choice(n_feats, size=k, replace=False)]
            X_del_shap.loc[i, top_cols] = np.nan
            X_del_rand.loc[i, rand_cols] = np.nan
            X_keep_shap.loc[i, top_cols] = X_clean.loc[i, top_cols]

        p_del_shap = _predict(X_del_shap)[np.arange(n_samples), pred_idx]
        p_del_rand = _predict(X_del_rand)[np.arange(n_samples), pred_idx]
        p_keep_shap = _predict(X_keep_shap)[np.arange(n_samples), pred_idx]

        shap_del_curve.append(float(np.mean(p_del_shap)))
        rand_del_curve.append(float(np.mean(p_del_rand)))

        if k in k_values:
            comp_by_k[f"k={k}"] = round(float(np.mean(p_orig - p_del_shap)), 6)
            rand_comp_by_k[f"k={k}"] = round(float(np.mean(p_orig - p_del_rand)), 6)
            suff_by_k[f"k={k}"] = round(float(np.mean(p_orig - p_keep_shap)), 6)

    x_axis = np.linspace(0.0, 1.0, len(shap_del_curve))
    shap_del_auc = float(np.trapezoid(shap_del_curve, x_axis))
    rand_del_auc = float(np.trapezoid(rand_del_curve, x_axis))

    return {
        "sample_count": int(n_samples),
        "comprehensiveness_shap": comp_by_k,
        "comprehensiveness_random_baseline": rand_comp_by_k,
        "sufficiency_shap": suff_by_k,
        "deletion_auc_shap": round(shap_del_auc, 6),
        "deletion_auc_random_baseline": round(rand_del_auc, 6),
        "deletion_auc_gain_over_random": round(rand_del_auc - shap_del_auc, 6),
        "deletion_curve_shap": [round(v, 6) for v in shap_del_curve],
        "deletion_curve_random": [round(v, 6) for v in rand_del_curve],
    }


def evaluate_stability(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    seeds: Sequence[int] = (11, 22, 33, 44, 55),
    top_k: int = 3,
    colsample_bytree: float = 0.85,
    subsample: float = 0.85,
) -> dict[str, Any]:
    """Evaluate TreeSHAP explanation stability across multiple training seeds (Experiment E9).

    Uses feature/row subsampling (`colsample_bytree`, `subsample` < 1.0) so different seeds
    genuinely induce distinct tree ensembles rather than identical deterministic trees.
    """
    if len(X_test) == 0 or len(seeds) < 2:
        return {"sample_count": int(len(X_test)), "seed_count": len(seeds)}

    feat_names = list(X_train.columns)
    shap_vectors_per_seed: list[np.ndarray] = []

    for sd in seeds:
        model = GBDTModel(
            seed=sd,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
        ).fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        pred_idx = np.argmax(probs, axis=1)
        expl = shap.TreeExplainer(model.model)
        cube, _ = _extract_shap_matrix(expl, X_test[feat_names])
        # Extract SHAP vector for each sample's predicted class: shape (n_test, n_features)
        mat = np.array([cube[i, :, pred_idx[i]] for i in range(len(X_test))], dtype=float)
        shap_vectors_per_seed.append(mat)

    jaccards: list[float] = []
    spearmans: list[float] = []

    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            ma, mb = shap_vectors_per_seed[a], shap_vectors_per_seed[b]
            for i in range(len(X_test)):
                top_a = set(np.argsort(-np.abs(ma[i]))[:top_k].tolist())
                top_b = set(np.argsort(-np.abs(mb[i]))[:top_k].tolist())
                union = top_a | top_b
                jaccards.append(len(top_a & top_b) / len(union) if union else 1.0)
                corr, _ = spearmanr(np.abs(ma[i]), np.abs(mb[i]))
                if not np.isnan(corr):
                    spearmans.append(float(corr))

    return {
        "sample_count": int(len(X_test)),
        "seeds": list(seeds),
        "top_k": top_k,
        "top_k_jaccard_mean": round(float(np.mean(jaccards)), 6) if jaccards else None,
        "top_k_jaccard_std": round(float(np.std(jaccards, ddof=0)), 6) if jaccards else None,
        "spearman_rank_corr_mean": round(float(np.mean(spearmans)), 6) if spearmans else None,
        "spearman_rank_corr_std": round(float(np.std(spearmans, ddof=0)), 6) if spearmans else None,
    }


def audit_mrt_observability_soundness(cards: Sequence[IncidentCard]) -> dict[str, Any]:
    """Verify that 0% of MRT IncidentCards falsely cite peer_state as an observed factor."""
    mrt_cards = [c for c in cards if c.source_type == "mrt"]
    violations = 0
    for card in mrt_cards:
        cited = {f.feature for f in card.top_factors}
        if cited & PEER_STATE_FEATURES:
            violations += 1
    n = len(mrt_cards)
    return {
        "mrt_cards_audited": n,
        "peer_state_violations": violations,
        "observability_soundness_rate": round(1.0 - (violations / n), 6) if n > 0 else None,
    }
