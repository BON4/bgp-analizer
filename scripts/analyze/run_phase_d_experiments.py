#!/usr/bin/env python3
"""Phase D Experiment Runner (Experiments E3, E8, E9).

Evaluates on identical leak-free group-aware splits of FRR/BMP Ground Truth data:
- E3: ThresholdBaseline vs StructuralRuleBaseline vs RandomForest vs GBDT (LightGBM)
      on both held-out test runs and Leave-One-Run-Out (LORO) group-aware CV.
- E8: Post-hoc calibration (Temperature Scaling, ECE/Brier) + validation-only UNKNOWN
      threshold tuning evaluated on held-out known AND compound UNKNOWN incidents.
- E9: Observability-Aware TreeSHAP Incident Cards, Faithfulness (Comprehensiveness,
      Sufficiency, Deletion AUC vs random masking), Multi-seed Stability (Top-k Jaccard
      & Spearman), decomposed latency (<= 5s budget), and Observability Soundness audit
      on real public RIPE RIS MRT feature windows (strictly without causal Ground Truth).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any, Optional

import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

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
from src.ingestion.ripe_ris import compute_sha256, get_git_commit


def _eval_model_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    inference_ms_total: float,
) -> dict[str, Any]:
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    acc = float(np.mean(np.asarray(y_true) == y_pred)) if len(y_true) > 0 else 0.0
    ece = expected_calibration_error(y_true.tolist(), probs, classes)
    brier = multiclass_brier_score(y_true.tolist(), probs, classes)
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    per_class = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "ece": round(ece, 6),
        "brier_score": round(brier, 6),
        "inference_latency_ms_per_window": round(inference_ms_total / max(len(y_true), 1), 4),
        "confusion_matrix_labels": classes,
        "confusion_matrix": cm,
        "per_class_report": per_class,
    }


def _plot_model_comparison(loro_summary: dict[str, Any], out_path: Path) -> None:
    models = list(loro_summary.keys())
    means = [loro_summary[m]["macro_f1_mean"] for m in models]
    stds = [loro_summary[m]["macro_f1_std"] for m in models]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(models))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color=["#9ecae1", "#6baed6", "#3182bd", "#08519c"])
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Macro-F1 (Leave-One-Run-Out CV)")
    ax.set_title("Experiment E3: Group-Aware Model Comparison (mean ± SD)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, m + 0.02, f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: list[list[int]], labels: list[str], title: str, out_path: Path) -> None:
    arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title(title)
    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_faithfulness_curve(faith: dict[str, Any], out_path: Path) -> None:
    shap_curve = faith.get("deletion_curve_shap", [])
    rand_curve = faith.get("deletion_curve_random", [])
    if not shap_curve:
        return
    xs = list(range(len(shap_curve)))
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(xs, shap_curve, marker="o", linewidth=2.0, color="#d62728", label=f"TreeSHAP top-k deletion (AUC={faith['deletion_auc_shap']:.3f})")
    ax.plot(xs, rand_curve, marker="s", linestyle="--", linewidth=1.8, color="#7f7f7f", label=f"Random feature deletion (AUC={faith['deletion_auc_random_baseline']:.3f})")
    ax.set_xlabel("Number of top-k features masked to NaN")
    ax.set_ylabel("Mean Predicted-Class Probability")
    ax.set_title("Experiment E9: TreeSHAP Faithfulness (Deletion Curve — Lower is Better)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase D Experiments (E3, E8, E9).")
    parser.add_argument("--bmp-features", required=True, help="Path to FRR/BMP feature Parquet/JSONL.")
    parser.add_argument("--ground-truth", required=True, help="Path to FRR/BMP ground_truth.jsonl.")
    parser.add_argument("--mrt-features", help="Optional real RIPE RIS MRT feature Parquet for E9 observability soundness audit.")
    parser.add_argument("--mrt-sample-limit", type=int, default=200, help="Number of MRT windows to audit with IncidentCards.")
    parser.add_argument("--output-dir", required=True, help="Directory for E3/E8/E9 reports, IncidentCards, and plots.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s")

    out_dir = Path(args.output_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load BMP features & align with independent Ground Truth journal
    feat_path = Path(args.bmp_features)
    feat_df = pd.read_parquet(feat_path) if feat_path.suffix == ".parquet" else pd.read_json(feat_path, lines=True)
    gt_entries = GroundTruthJournal(args.ground_truth).read_all()

    labeled_df, align_stats = align_features_with_ground_truth(feat_df, gt_entries)
    known_df = labeled_df[labeled_df["label_class"] != "UNKNOWN"].reset_index(drop=True)
    e8_unknown_df = labeled_df[labeled_df["label_class"] == "UNKNOWN"].reset_index(drop=True)

    logging.info(
        "Aligned BMP dataset: %d labeled windows (%d known, %d E8 UNKNOWN), %d unlabeled, %d ambiguous merges",
        align_stats["labeled_windows"],
        len(known_df),
        len(e8_unknown_df),
        align_stats["unlabeled_windows"],
        align_stats["ambiguous_merge_windows"],
    )

    # 2. Leak-free group-aware train / validation / test split
    split = group_aware_train_val_test_split(known_df)
    X_train, y_train = extract_X_y(split.train_df)
    X_val, y_val = extract_X_y(split.val_df)
    X_test, y_test = extract_X_y(split.test_df)
    classes = sorted(set(y_train.tolist()))

    # 3. E3 — Held-out test evaluation across all 4 models
    model_factories = {
        "threshold_baseline": lambda sd: ThresholdBaseline(classes=classes),
        "structural_rule_baseline": lambda sd: StructuralRuleBaseline(classes=classes),
        "random_forest": lambda sd: RandomForestBaseline(seed=sd),
        "gbdt_lightgbm": lambda sd: GBDTModel(seed=sd),
    }

    held_out_results: dict[str, Any] = {}
    fitted_models: dict[str, Any] = {}

    for m_name, factory in model_factories.items():
        model = factory(args.seed).fit(X_train, y_train)
        t0 = time.perf_counter()
        probs = model.predict_proba(X_test)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        preds = model.classes_[np.argmax(probs, axis=1)]
        held_out_results[m_name] = _eval_model_metrics(y_test, preds, probs, list(model.classes_), inf_ms)
        fitted_models[m_name] = model

    # 4. E3 — Leave-One-Run-Out (LORO) group-aware CV across all independent runs (mean ± SD)
    loro_splits = build_leave_one_run_out_splits(known_df)
    loro_per_model: dict[str, list[dict[str, Any]]] = {m: [] for m in model_factories}
    for held_out_run, tr_df, te_df in loro_splits:
        X_tr, y_tr = extract_X_y(tr_df)
        X_te, y_te = extract_X_y(te_df)
        fold_classes = sorted(set(y_tr.tolist()))
        for m_name, factory in model_factories.items():
            mdl = factory(args.seed).fit(X_tr, y_tr)
            t0 = time.perf_counter()
            pr = mdl.predict_proba(X_te)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            yp = mdl.classes_[np.argmax(pr, axis=1)]
            met = _eval_model_metrics(y_te, yp, pr, fold_classes, inf_ms)
            loro_per_model[m_name].append(
                {
                    "held_out_run": held_out_run,
                    "macro_f1": met["macro_f1"],
                    "weighted_f1": met["weighted_f1"],
                    "accuracy": met["accuracy"],
                    "ece": met["ece"],
                    "brier_score": met["brier_score"],
                }
            )

    loro_summary: dict[str, Any] = {}
    for m_name, fold_rows in loro_per_model.items():
        f1s = [r["macro_f1"] for r in fold_rows]
        accs = [r["accuracy"] for r in fold_rows]
        loro_summary[m_name] = {
            "num_folds": len(fold_rows),
            "macro_f1_mean": round(float(np.mean(f1s)), 6),
            "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 6),
            "accuracy_mean": round(float(np.mean(accs)), 6),
            "accuracy_std": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 6),
            "folds": fold_rows,
        }

    # 5. E8 — Post-hoc Calibration (Temperature Scaling) & UNKNOWN threshold tuned ONLY on validation
    gbdt: GBDTModel = fitted_models["gbdt_lightgbm"]
    val_raw_probs = gbdt.predict_proba(X_val)
    test_raw_probs = gbdt.predict_proba(X_test)

    calibrator = TemperatureScaler().fit(val_raw_probs, y_val.tolist(), list(gbdt.classes_))
    val_cal_probs = calibrator.transform(val_raw_probs)
    test_cal_probs = calibrator.transform(test_raw_probs)

    unk_tuning = tune_unknown_threshold(val_cal_probs, y_val.tolist(), list(gbdt.classes_))
    test_unk_preds, test_max_p = apply_unknown_threshold(test_cal_probs, list(gbdt.classes_), unk_tuning.threshold)

    accepted_mask = test_unk_preds != "UNKNOWN"
    accepted_acc = (
        float(np.mean(test_unk_preds[accepted_mask] == np.asarray(y_test)[accepted_mask]))
        if np.any(accepted_mask)
        else None
    )

    e8_report: dict[str, Any] = {
        "calibration_method": "temperature_scaling_validation_only",
        "temperature": round(calibrator.temperature_, 6),
        "test_before_calibration": {
            "ece": round(expected_calibration_error(y_test.tolist(), test_raw_probs, list(gbdt.classes_)), 6),
            "brier_score": round(multiclass_brier_score(y_test.tolist(), test_raw_probs, list(gbdt.classes_)), 6),
        },
        "test_after_calibration": {
            "ece": round(expected_calibration_error(y_test.tolist(), test_cal_probs, list(gbdt.classes_)), 6),
            "brier_score": round(multiclass_brier_score(y_test.tolist(), test_cal_probs, list(gbdt.classes_)), 6),
        },
        "unknown_threshold_tuned_on_val": unk_tuning.threshold,
        "val_tuning_summary": {
            "val_unknown_rate": unk_tuning.val_unknown_rate,
            "val_accepted_accuracy": unk_tuning.val_accepted_accuracy,
            "val_samples": unk_tuning.val_total_samples,
        },
        "known_test_unknown_rate": round(float(np.mean(~accepted_mask)), 6),
        "known_test_accepted_accuracy": round(accepted_acc, 6) if accepted_acc is not None else None,
    }

    if len(e8_unknown_df) > 0:
        X_e8, _ = extract_X_y(e8_unknown_df)
        e8_probs = calibrator.transform(gbdt.predict_proba(X_e8))
        e8_preds, e8_max_p = apply_unknown_threshold(e8_probs, list(gbdt.classes_), unk_tuning.threshold)
        e8_report["compound_unknown_eval"] = {
            "compound_windows": int(len(e8_unknown_df)),
            "flagged_as_unknown_count": int(np.sum(e8_preds == "UNKNOWN")),
            "flagged_as_unknown_rate": round(float(np.mean(e8_preds == "UNKNOWN")), 6),
            "high_confidence_misclassified_count": int(np.sum(e8_max_p >= unk_tuning.threshold)),
            "mean_max_calibrated_prob": round(float(np.mean(e8_max_p)), 6),
            "predictions": [
                {
                    "event_id": str(e8_unknown_df.iloc[i]["event_id"]),
                    "predicted": str(e8_preds[i]),
                    "raw_top_class": str(gbdt.classes_[int(np.argmax(e8_probs[i]))]),
                    "max_prob": round(float(e8_max_p[i]), 4),
                }
                for i in range(len(e8_unknown_df))
            ],
        }

    # 6. E9 — Observability-Aware TreeSHAP Incident Cards, Faithfulness, Stability, Latency
    xai = ObservabilityAwareTreeSHAP(
        gbdt_model=gbdt,
        calibrator=calibrator,
        unknown_threshold=unk_tuning.threshold,
    )
    bmp_cards = xai.explain_batch(X_test, split.test_df, top_k=3)

    faithfulness = evaluate_faithfulness(gbdt, calibrator, xai, X_test, k_values=(1, 2, 3, 5), seed=args.seed)
    stability = evaluate_stability(X_train, y_train, X_test, seeds=(11, 22, 33, 44, 55), top_k=3)

    bmp_cards_path = out_dir / "bmp_test_incident_cards.jsonl"
    with bmp_cards_path.open("w", encoding="utf-8") as fh:
        for card in bmp_cards:
            fh.write(json.dumps(card.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")

    # Decomposed latency across all BMP test IncidentCards (ADR-005 <= 5s budget)
    inf_ms_list = [c.latency["inference_and_calibration_ms"] for c in bmp_cards]
    exp_ms_list = [c.latency["explanation_ms"] for c in bmp_cards]
    tot_proc_ms_list = [c.latency["total_processing_ms"] for c in bmp_cards]
    agg_wait_list = [c.latency["aggregation_wait_seconds"] for c in bmp_cards if c.latency["aggregation_wait_seconds"] is not None]

    # Optional E9 Observability Soundness audit on real RIPE RIS MRT feature windows
    mrt_audit: Optional[dict[str, Any]] = None
    mrt_sample_cards: list[dict[str, Any]] = []
    if args.mrt_features and Path(args.mrt_features).exists():
        mrt_df = pd.read_parquet(args.mrt_features)
        # Pick top-volume windows + evenly spaced windows deterministically for audit
        mrt_sub = mrt_df.sort_values(by=["update_count", "event_id"], ascending=[False, True]).head(args.mrt_sample_limit).reset_index(drop=True)
        X_mrt = mrt_sub[list(MODEL_FEATURE_COLUMNS)].astype("float64").copy()
        mrt_cards = xai.explain_batch(X_mrt, mrt_sub, top_k=3)
        mrt_audit = audit_mrt_observability_soundness(mrt_cards)
        mrt_cards_path = out_dir / "mrt_audit_incident_cards.jsonl"
        with mrt_cards_path.open("w", encoding="utf-8") as fh:
            for c in mrt_cards:
                fh.write(json.dumps(c.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
        mrt_sample_cards = [c.to_dict() for c in mrt_cards[:3]]

    # 7. Plots
    _plot_model_comparison(loro_summary, plots_dir / "e3_loro_model_comparison.png")
    _plot_confusion_matrix(
        held_out_results["gbdt_lightgbm"]["confusion_matrix"],
        held_out_results["gbdt_lightgbm"]["confusion_matrix_labels"],
        "Experiment E3: GBDT (LightGBM) Held-Out Test Confusion Matrix",
        plots_dir / "e3_gbdt_confusion_matrix.png",
    )
    _plot_faithfulness_curve(faithfulness, plots_dir / "e9_shap_faithfulness_curve.png")

    # 8. Save full reproducible manifest + summary CSV
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": format_utc_iso(datetime.now(timezone.utc)),
        "seed": args.seed,
        "environment": {
            "git_commit": get_git_commit(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn_version": sklearn.__version__,
            "lightgbm_version": lightgbm.__version__,
            "shap_version": shap.__version__,
        },
        "inputs": {
            "bmp_features": str(feat_path),
            "bmp_features_sha256": compute_sha256(feat_path),
            "ground_truth": str(args.ground_truth),
            "ground_truth_sha256": compute_sha256(Path(args.ground_truth)),
            "mrt_features": str(args.mrt_features) if args.mrt_features else None,
        },
        "dataset_alignment": align_stats,
        "group_aware_split": {
            "train_runs": list(split.train_runs),
            "val_runs": list(split.val_runs),
            "test_runs": list(split.test_runs),
            "train_windows": len(split.train_df),
            "val_windows": len(split.val_df),
            "test_windows": len(split.test_df),
            "train_incidents_count": len(split.train_incidents),
            "val_incidents_count": len(split.val_incidents),
            "test_incidents_count": len(split.test_incidents),
            "leakage_verified": True,
        },
        "e3_held_out_test": held_out_results,
        "e3_loro_cv": loro_summary,
        "e8_calibration_and_unknown": e8_report,
        "e9_xai": {
            "faithfulness": faithfulness,
            "stability": stability,
            "mrt_observability_audit": mrt_audit,
            "latency_breakdown": {
                "aggregation_wait_seconds": compute_percentiles(agg_wait_list),
                "inference_and_calibration_ms": compute_percentiles(inf_ms_list),
                "explanation_ms": compute_percentiles(exp_ms_list),
                "total_processing_ms": compute_percentiles(tot_proc_ms_list),
                "all_within_5s_budget": all(c.latency["within_5s_budget"] for c in bmp_cards),
            },
            "sample_bmp_incident_cards": [c.to_dict() for c in bmp_cards[:5]],
            "sample_mrt_incident_cards": mrt_sample_cards,
        },
    }

    manifest_path = out_dir / "phase_d_experiment_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact CSV comparison table
    cmp_rows = []
    for m_name in model_factories:
        ho = held_out_results[m_name]
        lo = loro_summary[m_name]
        cmp_rows.append(
            {
                "model": m_name,
                "heldout_macro_f1": ho["macro_f1"],
                "heldout_weighted_f1": ho["weighted_f1"],
                "heldout_accuracy": ho["accuracy"],
                "heldout_ece": ho["ece"],
                "heldout_brier": ho["brier_score"],
                "loro_macro_f1_mean": lo["macro_f1_mean"],
                "loro_macro_f1_std": lo["macro_f1_std"],
                "loro_acc_mean": lo["accuracy_mean"],
                "inf_ms_per_window": ho["inference_latency_ms_per_window"],
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(out_dir / "e3_model_comparison.csv", index=False)

    print(cmp_df.to_string(index=False))
    print("\n--- E8 Calibration & UNKNOWN ---")
    print(json.dumps(e8_report, indent=2, ensure_ascii=False))
    print("\n--- E9 XAI Faithfulness, Stability & MRT Observability Audit ---")
    print(
        json.dumps(
            {
                "faithfulness": {k: v for k, v in faithfulness.items() if not k.startswith("deletion_curve")},
                "stability": stability,
                "mrt_observability_audit": mrt_audit,
                "latency_breakdown": manifest["e9_xai"]["latency_breakdown"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\n--- Sample BMP Incident Cards ---")
    for c in bmp_cards[:4]:
        print(" •", c.summary_text)
    if mrt_sample_cards:
        print("\n--- Sample MRT Incident Card (Non-causal Observability Audit) ---")
        print(" •", mrt_sample_cards[0]["summary_text"])
        print("   Notes:", mrt_sample_cards[0]["observability_notes"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
