#!/usr/bin/env python3
"""Phase E Full Experimental Suite Runner (E3, E4/E5, E7, E8, E9).

Combines multi-run FRR/BMP datasets (4-node primary + 6-node alternative topology for E7),
plus real public RIPE RIS (E4) and RouteViews (E5) MRT feature datasets, computing:
- E3: Multi-round LORO CV (e.g. 15 folds / 105 incidents) with mean, SD, 95% t-CI,
      and paired statistical comparisons across Threshold, Structural Rules, Random Forest, and GBDT.
- E7: Zero-shot topology transfer (trained ONLY on 4-node topology, evaluated blind on 6-node topology).
- E8: Validation-only Temperature Scaling (ECE/Brier) & UNKNOWN threshold evaluation on held-out + compound UNKNOWN.
- E9: Observability-Aware TreeSHAP Faithfulness, Stress-tested Multi-seed Stability, decomposed latency (<= 5s),
      and Observability Soundness audit on BOTH RIPE RIS and RouteViews MRT windows.
- E4/E5: Comparative descriptive distribution table of RIPE RIS vs RouteViews (strictly non-causal).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Optional, Sequence

import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import shap
import sklearn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bgp.models import format_utc_iso
from src.classification.calibration import (
    TemperatureScaler,
    apply_unknown_threshold,
    expected_calibration_error,
    multiclass_brier_score,
    tune_unknown_threshold,
)
from src.classification.dataset import (
    MODEL_FEATURE_COLUMNS,
    align_features_with_ground_truth,
    build_leave_one_run_out_splits,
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
    audit_mrt_observability_soundness,
    evaluate_faithfulness,
    evaluate_stability,
)
from src.correlation.evaluation import compute_percentiles
from src.ingestion.ground_truth import GroundTruthJournal
from src.ingestion.ripe_ris import get_git_commit


def _mean_sd_ci95(values: Sequence[float]) -> dict[str, Optional[float]]:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_low": None, "ci95_high": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": round(mean, 6), "sd": 0.0, "ci95_low": round(mean, 6), "ci95_high": round(mean, 6)}
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    return {
        "n": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "ci95_low": round(mean - t_crit * se, 6),
        "ci95_high": round(mean + t_crit * se, 6),
    }


def _paired_comparison(a_vals: Sequence[float], b_vals: Sequence[float], name_a: str, name_b: str) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diff = a - b
    stats_diff = _mean_sd_ci95(diff.tolist())
    # Paired t-test & Wilcoxon signed-rank (handle all-zero diff gracefully)
    if np.allclose(diff, 0.0):
        t_p = 1.0
        w_p = 1.0
    else:
        _, t_p_raw = sp_stats.ttest_rel(a, b)
        t_p = float(t_p_raw) if not np.isnan(t_p_raw) else 1.0
        try:
            _, w_p_raw = sp_stats.wilcoxon(diff, zero_method="wilcox")
            w_p = float(w_p_raw)
        except ValueError:
            w_p = 1.0
    return {
        "pair": f"{name_a} - {name_b}",
        "diff_mean": stats_diff["mean"],
        "diff_sd": stats_diff["sd"],
        "diff_ci95_low": stats_diff["ci95_low"],
        "diff_ci95_high": stats_diff["ci95_high"],
        "paired_ttest_p": round(t_p, 6),
        "wilcoxon_p": round(w_p, 6),
        "wins_a": int(np.sum(diff > 1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "wins_b": int(np.sum(diff < -1e-9)),
    }


def _load_and_align(feature_paths: Sequence[str], gt_paths: Sequence[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    assert len(feature_paths) == len(gt_paths), "Each --bmp-features entry must have a matching --ground-truth entry"
    dfs = []
    agg_stats = {"total_feature_windows": 0, "labeled_windows": 0, "unlabeled_windows": 0, "ambiguous_merge_windows": 0}
    for fp_str, gt_str in zip(feature_paths, gt_paths):
        fp = Path(fp_str)
        fdf = pd.read_parquet(fp) if fp.suffix == ".parquet" else pd.read_json(fp, lines=True)
        gt = GroundTruthJournal(gt_str).read_all()
        aligned, st = align_features_with_ground_truth(fdf, gt)
        dfs.append(aligned)
        for k in agg_stats:
            agg_stats[k] += st[k]
    return pd.concat(dfs, ignore_index=True), agg_stats


def _eval_preds(y_true: pd.Series, probs: np.ndarray, classes: list[str]) -> dict[str, Any]:
    preds = np.asarray(classes)[np.argmax(probs, axis=1)]
    return {
        "macro_f1": round(float(f1_score(y_true, preds, labels=classes, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, preds, labels=classes, average="weighted", zero_division=0)), 6),
        "accuracy": round(float(np.mean(np.asarray(y_true) == preds)), 6),
        "ece": round(expected_calibration_error(y_true.tolist(), probs, classes), 6),
        "brier_score": round(multiclass_brier_score(y_true.tolist(), probs, classes), 6),
        "confusion_matrix_labels": classes,
        "confusion_matrix": confusion_matrix(y_true, preds, labels=classes).tolist(),
        "per_class_report": classification_report(y_true, preds, labels=classes, output_dict=True, zero_division=0),
    }


def _plot_e3_e7_comparison(loro_summary: dict[str, Any], e7_results: Optional[dict[str, Any]], out_path: Path) -> None:
    models = list(loro_summary.keys())
    loro_means = [loro_summary[m]["macro_f1"]["mean"] for m in models]
    loro_errs = [
        (loro_summary[m]["macro_f1"]["ci95_high"] - loro_summary[m]["macro_f1"]["mean"])
        for m in models
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(models))
    w = 0.36
    if e7_results:
        e7_vals = [e7_results[m]["macro_f1"] for m in models]
        b1 = ax.bar(x - w / 2, loro_means, w, yerr=loro_errs, capsize=5, color="#3182bd", label="E3: 4-node LORO CV (mean ± 95% CI)")
        b2 = ax.bar(x + w / 2, e7_vals, w, color="#31a354", label="E7: Zero-shot Transfer to 6-node Topology")
        for bar, v in zip(b1, loro_means):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        for bar, v in zip(b2, e7_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    else:
        b1 = ax.bar(x, loro_means, 0.55, yerr=loro_errs, capsize=5, color="#3182bd", label="E3: 4-node LORO CV (mean ± 95% CI)")
        for bar, v in zip(b1, loro_means):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Phase E: Model Quality (E3 15-Fold LORO CV) & Topology Transfer (E7 4->6 Nodes)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_faithfulness(faith: dict[str, Any], out_path: Path) -> None:
    sc = faith.get("deletion_curve_shap", [])
    rc = faith.get("deletion_curve_random", [])
    if not sc:
        return
    xs = list(range(len(sc)))
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.plot(xs, sc, marker="o", linewidth=2.2, color="#d62728", label=f"TreeSHAP top-k deletion (AUC={faith['deletion_auc_shap']:.3f})")
    ax.plot(xs, rc, marker="s", linestyle="--", linewidth=1.8, color="#7f7f7f", label=f"Random feature deletion (AUC={faith['deletion_auc_random_baseline']:.3f})")
    ax.set_xlabel("Number of top-k features masked to NaN")
    ax.set_ylabel("Mean Predicted-Class Probability")
    ax.set_title("Phase E (E9): TreeSHAP Faithfulness Deletion Curve (Lower is Better)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _summarize_mrt_dataset(parquet_path: Path, xai: ObservabilityAwareTreeSHAP, limit: int = 300) -> dict[str, Any]:
    df = pd.read_parquet(parquet_path)
    sub = df.sort_values(by=["update_count", "event_id"], ascending=[False, True]).head(limit).reset_index(drop=True)
    X_m = sub[list(MODEL_FEATURE_COLUMNS)].astype("float64").copy()
    cards = xai.explain_batch(X_m, sub, top_k=3)
    audit = audit_mrt_observability_soundness(cards)
    pred_dist = pd.Series([c.predicted_class for c in cards]).value_counts().to_dict()
    return {
        "source_parquet": str(parquet_path),
        "total_windows": int(len(df)),
        "updates_per_window": compute_percentiles(df["update_count"].astype(float).tolist()),
        "unique_prefixes_per_window": compute_percentiles(df["unique_prefix_count"].astype(float).tolist()),
        "aggregation_wait_seconds": compute_percentiles(df["aggregation_wait_seconds"].astype(float).tolist()),
        "avail_peer_state_true_count": int(df["avail_peer_state"].sum()),
        "avail_as_path_fraction": round(float(df["avail_as_path"].mean()), 4),
        "observability_soundness_audit": audit,
        "non_causal_pattern_distribution_top_windows": pred_dist,
        "sample_cards": [c.to_dict() for c in cards[:2]],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Phase E experimental suite (E3, E4/E5, E7, E8, E9).")
    parser.add_argument("--bmp-features", nargs="+", required=True, help="Primary 4-node FRR/BMP feature files.")
    parser.add_argument("--ground-truth", nargs="+", required=True, help="Matching Ground Truth JSONL files.")
    parser.add_argument("--e7-features", help="Alternative 6-node FRR/BMP feature Parquet for E7 topology transfer.")
    parser.add_argument("--e7-ground-truth", help="Ground Truth JSONL for E7 6-node topology.")
    parser.add_argument("--ripe-ris-features", help="RIPE RIS MRT feature Parquet (E4 / E9 audit).")
    parser.add_argument("--routeviews-features", help="RouteViews MRT feature Parquet (E5 / E9 audit).")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s")
    out_dir = Path(args.output_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & align primary 4-node multi-round BMP dataset
    labeled_4n, align_4n = _load_and_align(args.bmp_features, args.ground_truth)
    known_4n = labeled_4n[labeled_4n["label_class"] != "UNKNOWN"].reset_index(drop=True)
    unk_4n = labeled_4n[labeled_4n["label_class"] == "UNKNOWN"].reset_index(drop=True)
    classes = sorted(known_4n["label_class"].unique().tolist())

    logging.info(
        "Primary 4-node dataset: %d known windows (%d incidents, %d runs), %d E8 UNKNOWN windows",
        len(known_4n),
        known_4n["incident_id"].nunique(),
        known_4n["run_id"].nunique(),
        len(unk_4n),
    )

    model_factories = {
        "threshold_baseline": lambda sd: ThresholdBaseline(classes=classes),
        "structural_rule_baseline": lambda sd: StructuralRuleBaseline(classes=classes),
        "random_forest": lambda sd: RandomForestBaseline(seed=sd),
        "gbdt_lightgbm": lambda sd: GBDTModel(seed=sd),
        "gbdt_topo_invariant": lambda sd: GBDTModel(seed=sd, colsample_bytree=0.6, subsample=0.85),
    }
    topo_inv_cols = [c for c in MODEL_FEATURE_COLUMNS if c != "as_path_length_mean"]

    # 2. E3: Multi-round Leave-One-Run-Out CV with 95% CI & paired comparisons
    loro_splits = build_leave_one_run_out_splits(known_4n)
    loro_f1_per_model: dict[str, list[float]] = {m: [] for m in model_factories}
    loro_acc_per_model: dict[str, list[float]] = {m: [] for m in model_factories}
    loro_ece_per_model: dict[str, list[float]] = {m: [] for m in model_factories}
    loro_inf_ms_per_model: dict[str, list[float]] = {m: [] for m in model_factories}

    for held_run, tr_df, te_df in loro_splits:
        X_tr, y_tr = extract_X_y(tr_df)
        X_te, y_te = extract_X_y(te_df)
        for m_name, factory in model_factories.items():
            cols_use = topo_inv_cols if m_name == "gbdt_topo_invariant" else list(MODEL_FEATURE_COLUMNS)
            mdl = factory(args.seed).fit(X_tr[cols_use], y_tr)
            t0 = time.perf_counter()
            pr = mdl.predict_proba(X_te[cols_use])
            inf_ms = (time.perf_counter() - t0) * 1000.0 / max(len(X_te), 1)
            ev = _eval_preds(y_te, pr, list(mdl.classes_))
            loro_f1_per_model[m_name].append(ev["macro_f1"])
            loro_acc_per_model[m_name].append(ev["accuracy"])
            loro_ece_per_model[m_name].append(ev["ece"])
            loro_inf_ms_per_model[m_name].append(inf_ms)

    loro_summary = {
        m: {
            "macro_f1": _mean_sd_ci95(loro_f1_per_model[m]),
            "accuracy": _mean_sd_ci95(loro_acc_per_model[m]),
            "ece": _mean_sd_ci95(loro_ece_per_model[m]),
            "inference_ms_per_window": _mean_sd_ci95(loro_inf_ms_per_model[m]),
        }
        for m in model_factories
    }

    paired_tests = [
        _paired_comparison(loro_f1_per_model["gbdt_lightgbm"], loro_f1_per_model["threshold_baseline"], "gbdt_lightgbm", "threshold_baseline"),
        _paired_comparison(loro_f1_per_model["gbdt_topo_invariant"], loro_f1_per_model["threshold_baseline"], "gbdt_topo_invariant", "threshold_baseline"),
        _paired_comparison(loro_f1_per_model["gbdt_lightgbm"], loro_f1_per_model["structural_rule_baseline"], "gbdt_lightgbm", "structural_rule_baseline"),
        _paired_comparison(loro_f1_per_model["random_forest"], loro_f1_per_model["threshold_baseline"], "random_forest", "threshold_baseline"),
        _paired_comparison(loro_f1_per_model["gbdt_topo_invariant"], loro_f1_per_model["random_forest"], "gbdt_topo_invariant", "random_forest"),
    ]

    # 3. Held-out split on 4-node for E8 (Calibration + UNKNOWN) and E9 (XAI)
    split = group_aware_train_val_test_split(known_4n)
    X_tr_ho, y_tr_ho = extract_X_y(split.train_df)
    X_va_ho, y_va_ho = extract_X_y(split.val_df)
    X_te_ho, y_te_ho = extract_X_y(split.test_df)

    gbdt_ho = GBDTModel(seed=args.seed).fit(X_tr_ho, y_tr_ho)
    cal = TemperatureScaler().fit(gbdt_ho.predict_proba(X_va_ho), y_va_ho.tolist(), list(gbdt_ho.classes_))
    val_cal_p = cal.transform(gbdt_ho.predict_proba(X_va_ho))
    test_raw_p = gbdt_ho.predict_proba(X_te_ho)
    test_cal_p = cal.transform(test_raw_p)

    unk_res = tune_unknown_threshold(val_cal_p, y_va_ho.tolist(), list(gbdt_ho.classes_))
    test_unk_preds, _ = apply_unknown_threshold(test_cal_p, list(gbdt_ho.classes_), unk_res.threshold)
    acc_mask = test_unk_preds != "UNKNOWN"
    accepted_acc = float(np.mean(test_unk_preds[acc_mask] == np.asarray(y_te_ho)[acc_mask])) if np.any(acc_mask) else None

    e8_report: dict[str, Any] = {
        "temperature": round(cal.temperature_, 6),
        "test_before_calibration": {
            "ece": round(expected_calibration_error(y_te_ho.tolist(), test_raw_p, list(gbdt_ho.classes_)), 6),
            "brier_score": round(multiclass_brier_score(y_te_ho.tolist(), test_raw_p, list(gbdt_ho.classes_)), 6),
        },
        "test_after_calibration": {
            "ece": round(expected_calibration_error(y_te_ho.tolist(), test_cal_p, list(gbdt_ho.classes_)), 6),
            "brier_score": round(multiclass_brier_score(y_te_ho.tolist(), test_cal_p, list(gbdt_ho.classes_)), 6),
        },
        "unknown_threshold_val_only": unk_res.threshold,
        "known_test_unknown_rate": round(float(np.mean(~acc_mask)), 6),
        "known_test_accepted_accuracy": round(accepted_acc, 6) if accepted_acc is not None else None,
    }
    if len(unk_4n) > 0:
        X_u, _ = extract_X_y(unk_4n)
        u_probs = cal.transform(gbdt_ho.predict_proba(X_u))
        u_preds, u_maxp = apply_unknown_threshold(u_probs, list(gbdt_ho.classes_), unk_res.threshold)
        e8_report["compound_unknown_eval"] = {
            "compound_windows": int(len(unk_4n)),
            "flagged_as_unknown_count": int(np.sum(u_preds == "UNKNOWN")),
            "flagged_as_unknown_rate": round(float(np.mean(u_preds == "UNKNOWN")), 6),
            "high_confidence_misclassified_count": int(np.sum(u_maxp >= unk_res.threshold)),
            "mean_max_calibrated_prob": round(float(np.mean(u_maxp)), 6),
        }

    # 4. E7: Zero-shot Topology Transfer (Train on ALL 4-node known -> Blind test on 6-node topology)
    e7_report: Optional[dict[str, Any]] = None
    if args.e7_features and args.e7_ground_truth:
        labeled_6n, align_6n = _load_and_align([args.e7_features], [args.e7_ground_truth])
        known_6n = labeled_6n[labeled_6n["label_class"] != "UNKNOWN"].reset_index(drop=True)
        X_all4, y_all4 = extract_X_y(known_4n)
        X_6n, y_6n = extract_X_y(known_6n)
        e7_models: dict[str, Any] = {}
        for m_name, factory in model_factories.items():
            cols_use = topo_inv_cols if m_name == "gbdt_topo_invariant" else list(MODEL_FEATURE_COLUMNS)
            mdl = factory(args.seed).fit(X_all4[cols_use], y_all4)
            pr6 = mdl.predict_proba(X_6n[cols_use])
            e7_models[m_name] = _eval_preds(y_6n, pr6, list(mdl.classes_))
        e7_report = {
            "alignment": align_6n,
            "train_topology": "topo_4node_diamond_v1",
            "test_topology": "topo_6node_2tier_v1",
            "test_windows": int(len(known_6n)),
            "test_incidents": int(known_6n["incident_id"].nunique()),
            "models": e7_models,
        }

    # 5. E9: TreeSHAP Faithfulness, Stress-tested Stability (colsample=0.85, subsample=0.85), Latency, & MRT Audits
    xai = ObservabilityAwareTreeSHAP(gbdt_ho, calibrator=cal, unknown_threshold=unk_res.threshold)
    bmp_cards = xai.explain_batch(X_te_ho, split.test_df, top_k=3)
    faith = evaluate_faithfulness(gbdt_ho, cal, xai, X_te_ho, k_values=(1, 2, 3, 5), seed=args.seed)
    stab = evaluate_stability(
        X_tr_ho, y_tr_ho, X_te_ho,
        seeds=(11, 22, 33, 44, 55),
        top_k=3,
        colsample_bytree=0.85,
        subsample=0.85,
    )

    latency_breakdown = {
        "aggregation_wait_seconds": compute_percentiles([c.latency["aggregation_wait_seconds"] for c in bmp_cards if c.latency["aggregation_wait_seconds"] is not None]),
        "inference_and_calibration_ms": compute_percentiles([c.latency["inference_and_calibration_ms"] for c in bmp_cards]),
        "explanation_ms": compute_percentiles([c.latency["explanation_ms"] for c in bmp_cards]),
        "total_processing_ms": compute_percentiles([c.latency["total_processing_ms"] for c in bmp_cards]),
        "all_within_5s_budget": all(c.latency["within_5s_budget"] for c in bmp_cards),
    }

    # E4 & E5: RIPE RIS vs RouteViews MRT distributions + Observability Soundness
    public_audit: dict[str, Any] = {}
    if args.ripe_ris_features and Path(args.ripe_ris_features).exists():
        public_audit["e4_ripe_ris"] = _summarize_mrt_dataset(Path(args.ripe_ris_features), xai, limit=300)
    if args.routeviews_features and Path(args.routeviews_features).exists():
        public_audit["e5_routeviews"] = _summarize_mrt_dataset(Path(args.routeviews_features), xai, limit=300)

    # Plots
    _plot_e3_e7_comparison(loro_summary, e7_report["models"] if e7_report else None, plots_dir / "phase_e_e3_e7_comparison.png")
    _plot_faithfulness(faith, plots_dir / "phase_e_e9_faithfulness.png")

    report = {
        "schema_version": "1.0",
        "generated_at_utc": format_utc_iso(datetime.now(timezone.utc)),
        "seed": args.seed,
        "environment": {
            "git_commit": get_git_commit(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "shap": shap.__version__,
        },
        "primary_4node_alignment": align_4n,
        "primary_4node_counts": {
            "known_windows": int(len(known_4n)),
            "known_incidents": int(known_4n["incident_id"].nunique()),
            "independent_runs": int(known_4n["run_id"].nunique()),
            "compound_unknown_windows": int(len(unk_4n)),
        },
        "e3_loro_cv": loro_summary,
        "e3_paired_comparisons": paired_tests,
        "e7_topology_transfer": e7_report,
        "e8_calibration_and_unknown": e8_report,
        "e9_xai": {
            "faithfulness": faith,
            "stability_subsampled": stab,
            "latency_breakdown": latency_breakdown,
            "sample_bmp_cards": [c.to_dict() for c in bmp_cards[:5]],
        },
        "e4_e5_public_mrt": public_audit,
    }

    report_path = out_dir / "phase_e_full_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact CSV summary
    rows = []
    for m in model_factories:
        f1_s = loro_summary[m]["macro_f1"]
        rows.append(
            {
                "model": m,
                "e3_loro_f1_mean": f1_s["mean"],
                "e3_loro_f1_sd": f1_s["sd"],
                "e3_loro_f1_ci95_lo": f1_s["ci95_low"],
                "e3_loro_f1_ci95_hi": f1_s["ci95_high"],
                "e3_loro_ece_mean": loro_summary[m]["ece"]["mean"],
                "e7_topo6_macro_f1": e7_report["models"][m]["macro_f1"] if e7_report else None,
                "e7_topo6_accuracy": e7_report["models"][m]["accuracy"] if e7_report else None,
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "phase_e_summary.csv", index=False)

    print(df_out.to_string(index=False))
    print("\n--- Paired Comparisons (E3 LORO Macro-F1) ---")
    print(json.dumps(paired_tests, indent=2))
    print("\n--- E8 Calibration & UNKNOWN ---")
    print(json.dumps(e8_report, indent=2))
    print("\n--- E9 XAI Faithfulness, Stability & Latency ---")
    print(
        json.dumps(
            {
                "faithfulness": {k: v for k, v in faith.items() if not k.startswith("deletion_curve")},
                "stability_subsampled": stab,
                "latency_breakdown": latency_breakdown,
            },
            indent=2,
        )
    )
    if public_audit:
        print("\n--- E4 (RIPE RIS) vs E5 (RouteViews) MRT Audit ---")
        compact_pub = {
            k: {sk: sv for sk, sv in v.items() if sk != "sample_cards"}
            for k, v in public_audit.items()
        }
        print(json.dumps(compact_pub, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
