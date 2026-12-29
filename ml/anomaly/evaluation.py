"""End-to-end Module 5 unsupervised anomaly detection pipeline and evaluation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.anomaly.detectors import (  # noqa: E402
    BaseAnomalyDetector,
    IsolationForestDetector,
    LocalOutlierFactorDetector,
    StatisticalAnomalyDetector,
    TrainedDetectorOutput,
)
from ml.anomaly.explainer import generate_behavioral_indicators  # noqa: E402
from ml.anomaly.normalizer import ScoreNormalizer  # noqa: E402
from ml.anomaly.thresholding import analyze_anomaly_thresholds  # noqa: E402
from ml.features.feature_pipeline import FeatureEngineeringPipeline, load_feature_config  # noqa: E402
from ml.features.preprocessing import FeaturePreprocessor  # noqa: E402
from ml.models.data_loader import (  # noqa: E402
    LoadedFeatureSplits,
    get_group_columns,
    load_feature_splits,
    load_model_config,
)
from ml.models.metrics import compute_classification_metrics, sample_pr_roc_curves  # noqa: E402
from ml.models.predictor import FraudModelPredictor  # noqa: E402


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _save_anomaly_artifact(
    *,
    detector_id: str,
    estimator: Any,
    normalizer: ScoreNormalizer,
    anomaly_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Serialize detector + training-fitted ScoreNormalizer with SHA-256 integrity."""
    target_dir = anomaly_dir / detector_id
    target_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = target_dir / "detector.joblib"
    joblib.dump({"estimator": estimator, "normalizer": normalizer}, bundle_path)

    checksum = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 4)
    full_meta = {
        **metadata,
        "detector_id": detector_id,
        "artifact_path": str(bundle_path),
        "artifact_sha256": checksum,
        "artifact_size_mb": size_mb,
        "normalizer": normalizer.to_dict(),
        "dependency_versions": {
            "scikit-learn": _pkg_ver("scikit-learn"),
            "numpy": _pkg_ver("numpy"),
            "pandas": _pkg_ver("pandas"),
        },
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    (target_dir / "metadata.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    return full_meta


def _measure_detector_latency(
    wrapper: BaseAnomalyDetector,
    normalizer: ScoreNormalizer,
    X_sample: pd.DataFrame,
    *,
    n_single: int = 200,
) -> dict[str, Any]:
    """Measure batch throughput and single-transaction P50/P95/P99 anomaly latency."""
    X_arr = X_sample.to_numpy(dtype=np.float32)
    t_b0 = time.perf_counter()
    raw_b = wrapper.score_raw(X_arr)
    _ = normalizer.transform(raw_b)
    batch_sec = max(time.perf_counter() - t_b0, 1e-6)

    single_ms: list[float] = []
    limit = min(n_single, len(X_arr))
    for i in range(limit):
        row = X_arr[i : i + 1]
        t0 = time.perf_counter()
        _ = normalizer.transform(wrapper.score_raw(row))
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_ms = np.array(single_ms, dtype=np.float64) if single_ms else np.array([0.0])
    return {
        "batch_rows": int(len(X_arr)),
        "batch_duration_ms": round(batch_sec * 1000.0, 3),
        "batch_throughput_tx_per_sec": round(len(X_arr) / batch_sec, 2),
        "single_samples": limit,
        "latency_p50_ms": round(float(np.percentile(arr_ms, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(arr_ms, 99)), 4),
    }


def _score_distribution_stats(
    scores: np.ndarray,
    y_true: np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute overall and fraud-vs-genuine summary quantiles plus histogram bins."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int8)
    counts, edges = np.histogram(s, bins=bins, range=(0.0, 100.0))

    def _summary(arr: np.ndarray) -> dict[str, float]:
        if arr.size == 0:
            return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "overall": _summary(s),
        "genuine": _summary(s[y == 0]),
        "fraud": _summary(s[y == 1]),
        "histogram": [
            {
                "bin_start": round(float(edges[i]), 1),
                "bin_end": round(float(edges[i + 1]), 1),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ],
    }


def _compute_overlap_comparison(
    *,
    y_true: np.ndarray,
    sup_pred: np.ndarray,
    anom_pred: np.ndarray,
    split_name: str,
) -> dict[str, Any]:
    """Compare binary alert overlap between supervised Module 4 and unsupervised Module 5."""
    y = np.asarray(y_true, dtype=np.int8)
    s_f = np.asarray(sup_pred, dtype=np.int8)
    a_f = np.asarray(anom_pred, dtype=np.int8)

    fraud = y == 1
    genuine = y == 0

    both_tp = int(((s_f == 1) & (a_f == 1) & fraud).sum())
    sup_only_tp = int(((s_f == 1) & (a_f == 0) & fraud).sum())
    anom_only_tp = int(((s_f == 0) & (a_f == 1) & fraud).sum())
    missed_both = int(((s_f == 0) & (a_f == 0) & fraud).sum())

    sup_fp = int(((s_f == 1) & genuine).sum())
    anom_fp = int(((a_f == 1) & genuine).sum())
    additional_fp = int(((s_f == 0) & (a_f == 1) & genuine).sum())
    union_alerts = int(((s_f == 1) | (a_f == 1)).sum())
    sup_alerts = int((s_f == 1).sum())
    extra_alert_pct = round(100.0 * (union_alerts - sup_alerts) / max(len(y), 1), 4)

    worthwhile = anom_only_tp > 0 and (additional_fp / max(anom_only_tp, 1)) <= 25.0
    verdict = (
        f"Anomaly detection caught {anom_only_tp} additional fraud(s) missed by supervised ML "
        f"while adding {additional_fp} false-positive alert(s) (+{extra_alert_pct}% volume)."
    )
    return {
        "split": split_name,
        "total_rows": int(len(y)),
        "total_fraud": int(fraud.sum()),
        "detected_by_both": both_tp,
        "detected_only_supervised": sup_only_tp,
        "detected_only_anomaly": anom_only_tp,
        "missed_by_both": missed_both,
        "supervised_alerts": sup_alerts,
        "anomaly_alerts": int((a_f == 1).sum()),
        "combined_union_alerts": union_alerts,
        "supervised_fp": sup_fp,
        "anomaly_fp": anom_fp,
        "additional_genuine_fp_from_anomaly": additional_fp,
        "additional_alert_volume_pct": extra_alert_pct,
        "justifies_additional_fp_at_25_to_1_cost": worthwhile,
        "assessment": verdict,
    }


def _build_anomaly_type_and_step_breakdown(
    *,
    unscaled_X: pd.DataFrame,
    meta_df: pd.DataFrame,
    norm_scores: np.ndarray,
    flags: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Summarize anomaly detection rates across transaction types and simulated steps."""
    type_cols = [c for c in unscaled_X.columns if c.startswith("type_")]
    tx_types = np.full(len(unscaled_X), "UNKNOWN", dtype=object)
    for col in type_cols:
        t_name = col.removeprefix("type_")
        tx_types[unscaled_X[col].to_numpy() > 0.5] = t_name

    by_type: list[dict[str, Any]] = []
    for t_name in sorted(set(tx_types.tolist())):
        m = tx_types == t_name
        flagged = int(flags[m].sum())
        total = int(m.sum())
        by_type.append(
            {
                "type": t_name,
                "total": total,
                "flagged_anomalies": flagged,
                "anomaly_rate_pct": round(100.0 * flagged / max(total, 1), 4),
                "flagged_fraud": int(((flags == 1) & (y_true == 1) & m).sum()),
                "flagged_genuine": int(((flags == 1) & (y_true == 0) & m).sum()),
                "mean_anomaly_score": round(float(np.mean(norm_scores[m])), 3),
            }
        )

    steps = meta_df["step"].to_numpy() if "step" in meta_df.columns else np.ones(len(flags))
    by_step: list[dict[str, Any]] = []
    for s in sorted(set(steps.tolist())):
        m = steps == s
        flagged = int(flags[m].sum())
        total = int(m.sum())
        by_step.append(
            {
                "step": int(s),
                "total": total,
                "flagged_anomalies": flagged,
                "anomaly_rate_pct": round(100.0 * flagged / max(total, 1), 4),
                "mean_anomaly_score": round(float(np.mean(norm_scores[m])), 3),
            }
        )
    return {"by_transaction_type": by_type, "by_step": by_step}


def _run_synthetic_novel_behavior_tests(
    *,
    root: Path,
    splits: LoadedFeatureSplits,
    wrapper: BaseAnomalyDetector,
    normalizer: ScoreNormalizer,
    threshold: float,
    requires_scaling: bool,
    feature_cols: list[str],
    prep_path_str: str,
) -> dict[str, Any]:
    """Run controlled synthetic stress scenarios strictly tagged is_synthetic=True."""
    feat_cfg_path = root / "configs" / "features.yaml"
    prep_p = root / prep_path_str
    if not feat_cfg_path.exists() or not prep_p.exists():
        return {"is_synthetic": True, "scenarios": [], "note": "Feature config missing."}

    feat_cfg = load_feature_config(feat_cfg_path)
    pipeline = FeatureEngineeringPipeline(
        windows=tuple(int(w) for w in feat_cfg["windows"]["rolling_hours"]),
        min_history_for_zscore=int(feat_cfg["behavioral"]["min_history_for_zscore"]),
        min_train_step=int(splits.meta_train["step"].min()) if not splits.meta_train.empty else 1,
    )
    pipeline.preprocessor = FeaturePreprocessor.load(prep_p)
    if len(pipeline.ordered_feature_names) != len(splits.X_train.columns):
        # Test fixture with subset columns: skip full Module 3 pipeline replay cleanly
        return {
            "is_synthetic": True,
            "scenarios": [],
            "note": "Skipped full synthetic replay on compact unit-test schema.",
        }

    # Build a realistic account history across steps 1..12 before scoring step 13 scenarios
    state = pipeline.create_state()
    for s in range(1, 7):
        pipeline.transform_single_transaction(
            {
                "step": s,
                "type": "PAYMENT",
                "amount": 250.0,
                "nameOrig": "C_SYNTH_HIST",
                "oldbalanceOrg": 20000.0,
                "nameDest": "M_SYNTH_MERCH",
                "oldbalanceDest": 0.0,
            },
            state,
            commit_state=True,
        )

    scenarios_spec = [
        (
            "normal_baseline_payment",
            {
                "step": 13,
                "type": "PAYMENT",
                "amount": 260.0,
                "nameOrig": "C_SYNTH_HIST",
                "oldbalanceOrg": 18500.0,
                "nameDest": "M_SYNTH_MERCH",
                "oldbalanceDest": 0.0,
            },
        ),
        (
            "sudden_large_amount_spike",
            {
                "step": 13,
                "type": "TRANSFER",
                "amount": 950000.0,
                "nameOrig": "C_SYNTH_HIST",
                "oldbalanceOrg": 950000.0,
                "nameDest": "C_SYNTH_NEW_DEST",
                "oldbalanceDest": 0.0,
            },
        ),
        (
            "cold_start_high_cash_out",
            {
                "step": 13,
                "type": "CASH_OUT",
                "amount": 480000.0,
                "nameOrig": "C_SYNTH_COLD",
                "oldbalanceOrg": 480000.0,
                "nameDest": "C_SYNTH_DEST_2",
                "oldbalanceDest": 0.0,
            },
        ),
    ]

    # Inject a high-frequency burst into step 12 before scoring burst_account at step 13
    for _ in range(5):
        pipeline.transform_single_transaction(
            {
                "step": 12,
                "type": "TRANSFER",
                "amount": 5000.0,
                "nameOrig": "C_SYNTH_BURST",
                "oldbalanceOrg": 200000.0,
                "nameDest": "C_SYNTH_BURST_DST",
                "oldbalanceDest": 0.0,
            },
            state,
            commit_state=True,
        )
    scenarios_spec.append(
        (
            "high_frequency_velocity_burst",
            {
                "step": 13,
                "type": "TRANSFER",
                "amount": 175000.0,
                "nameOrig": "C_SYNTH_BURST",
                "oldbalanceOrg": 175000.0,
                "nameDest": "C_SYNTH_NEW_BURST_DST",
                "oldbalanceDest": 0.0,
            },
        )
    )

    scenario_rows: list[dict[str, Any]] = []
    for label, tx in scenarios_spec:
        unscaled_vec = pipeline.transform_single_transaction(
            tx, state, apply_preprocessor=True, apply_scaling=False, commit_state=False
        )
        model_vec = (
            pipeline.transform_single_transaction(
                tx, state, apply_preprocessor=True, apply_scaling=True, commit_state=False
            )
            if requires_scaling
            else unscaled_vec
        )
        X_one = pd.DataFrame([model_vec])[feature_cols].to_numpy(dtype=np.float32)
        raw_s = float(wrapper.score_raw(X_one)[0])
        norm_s = float(normalizer.transform(np.array([raw_s]))[0])
        scenario_rows.append(
            {
                "scenario": label,
                "is_synthetic": True,
                "tx_type": tx["type"],
                "amount": tx["amount"],
                "raw_anomaly_score": round(raw_s, 6),
                "normalized_anomaly_score": round(norm_s, 4),
                "flagged_at_selected_threshold": bool(norm_s >= threshold),
                "behavioral_indicators": generate_behavioral_indicators(unscaled_vec),
            }
        )

    return {
        "is_synthetic": True,
        "disclaimer": (
            "Synthetic behavioral perturbations kept strictly separate from PaySim metrics; "
            "demonstrates score sensitivity only, not real-world fraud generalization."
        ),
        "scenarios": scenario_rows,
    }


def _render_anomaly_visualizations(
    *,
    figures_dir: Path,
    comparison_rows: list[dict[str, Any]],
    curves_by_detector: dict[str, dict[str, list[dict[str, float]]]],
    selected_name: str,
    val_scores: np.ndarray,
    y_val: np.ndarray,
    val_cm: dict[str, int],
    test_cm: dict[str, int],
    threshold_report: dict[str, Any],
    overlap_val: dict[str, Any] | None,
    overlap_test: dict[str, Any] | None,
    test_breakdown: dict[str, Any],
    temporal_combined: list[dict[str, Any]],
) -> list[str]:
    """Render all 12 Module 5 visualizations from real PaySim outputs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    def _save(fig: plt.Figure, fname: str) -> None:
        p = figures_dir / fname
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 1. Anomaly score distribution (Validation)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(val_scores, bins=40, color="#2563eb", alpha=0.85, edgecolor="#0f172a")
    ax.axvline(
        threshold_report["selected_threshold"], color="#dc2626", linestyle="--", label="Threshold"
    )
    ax.set_title(f"Anomaly Score Distribution (Validation — {selected_name})")
    ax.set_xlabel("Normalized Anomaly Score (0-100 Index)")
    ax.set_ylabel("Transaction Count (Log Scale)")
    ax.set_yscale("log")
    ax.legend()
    _save(fig, "01_anomaly_score_distribution.png")

    # 2. Fraud vs genuine anomaly score distributions (Validation)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    df_box = pd.DataFrame(
        {
            "score": val_scores,
            "class": np.where(y_val == 1, "Fraud (Actual)", "Genuine (Actual)"),
        }
    )
    sns.boxplot(
        data=df_box,
        x="class",
        y="score",
        hue="class",
        ax=ax,
        palette=["#38bdf8", "#f43f5e"],
        legend=False,
    )
    ax.set_title(f"Fraud vs Genuine Anomaly Scores (Validation — {selected_name})")
    ax.set_ylabel("Normalized Anomaly Score (0-100)")
    ax.set_xlabel("")
    _save(fig, "02_fraud_vs_genuine_scores.png")

    # 3. Detector performance comparison
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = [r["display_name"] for r in comparison_rows]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(
        x - w / 2,
        [r["validation_metrics"]["pr_auc"] for r in comparison_rows],
        w,
        label="PR-AUC",
        color="#2563eb",
    )
    ax.bar(
        x + w / 2,
        [r["validation_metrics"]["roc_auc"] for r in comparison_rows],
        w,
        label="ROC-AUC",
        color="#0ea5e9",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Anomaly Detector Comparison (Validation Split)")
    ax.set_ylabel("Score")
    ax.legend()
    _save(fig, "03_detector_performance_comparison.png")

    # 4. PR curves
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for d_name, crv in curves_by_detector.items():
        pts = crv.get("pr_curve", [])
        if pts:
            ax.plot([p["recall"] for p in pts], [p["precision"] for p in pts], label=d_name)
    ax.set_title("Precision-Recall Curves (Validation — Unsupervised Detectors)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    _save(fig, "04_precision_recall_curves.png")

    # 5. ROC curves
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for d_name, crv in curves_by_detector.items():
        pts = crv.get("roc_curve", [])
        if pts:
            ax.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], label=d_name)
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Random")
    ax.set_title("ROC Curves (Validation — Unsupervised Detectors)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)
    _save(fig, "05_roc_curves.png")

    # 6. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, cm_d, lbl in ((axes[0], val_cm, "Validation"), (axes[1], test_cm, "Held-Out Test")):
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Normal", "Pred Anomaly"],
            yticklabels=["Actual Genuine", "Actual Fraud"],
        )
        ax.set_title(f"{selected_name}\n({lbl})")
    _save(fig, "06_confusion_matrices.png")

    # 7. Threshold vs alert volume
    sweep = threshold_report["sweep"]
    taus = [s["threshold_score"] for s in sweep]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(taus, [s["alert_rate_pct"] for s in sweep], color="#f59e0b", linewidth=2)
    ax.axvline(
        threshold_report["selected_threshold"], linestyle="--", color="#0f172a", label="Selected"
    )
    ax.set_title(f"Threshold vs Alert Rate % (Validation — {selected_name})")
    ax.set_xlabel("Normalized Anomaly Threshold (0-100)")
    ax.set_ylabel("Alert Volume (% of Transactions)")
    ax.legend()
    _save(fig, "07_threshold_vs_alert_volume.png")

    # 8. Threshold vs Precision & Recall
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(taus, [s["precision"] for s in sweep], label="Precision", color="#2563eb")
    ax.plot(taus, [s["recall"] for s in sweep], label="Recall", color="#dc2626")
    ax.plot(taus, [s["f1_score"] for s in sweep], label="F1-Score", color="#16a34a")
    ax.axvline(
        threshold_report["selected_threshold"], linestyle="--", color="#0f172a", label="Selected"
    )
    ax.set_title(f"Threshold vs Precision / Recall (Validation — {selected_name})")
    ax.set_xlabel("Normalized Anomaly Threshold (0-100)")
    ax.set_ylabel("Metric Value")
    ax.legend()
    _save(fig, "08_threshold_precision_recall.png")

    # 9. Supervised vs unsupervised overlap
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    cats = [
        "Both TP",
        "Supervised Only TP",
        "Anomaly Only TP",
        "Missed Both FN",
        "Extra Anomaly FP",
    ]
    v_vals = (
        [
            overlap_val["detected_by_both"],
            overlap_val["detected_only_supervised"],
            overlap_val["detected_only_anomaly"],
            overlap_val["missed_by_both"],
            overlap_val["additional_genuine_fp_from_anomaly"],
        ]
        if overlap_val
        else [0, 0, 0, 0, 0]
    )
    t_vals = (
        [
            overlap_test["detected_by_both"],
            overlap_test["detected_only_supervised"],
            overlap_test["detected_only_anomaly"],
            overlap_test["missed_by_both"],
            overlap_test["additional_genuine_fp_from_anomaly"],
        ]
        if overlap_test
        else [0, 0, 0, 0, 0]
    )
    cx = np.arange(len(cats))
    ax.bar(cx - 0.18, v_vals, 0.36, label="Validation", color="#3b82f6")
    ax.bar(cx + 0.18, t_vals, 0.36, label="Held-Out Test", color="#10b981")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, rotation=15, ha="right", fontsize=8)
    ax.set_title("Supervised (M4) vs Unsupervised (M5) Detection Overlap")
    ax.set_ylabel("Transaction Count")
    ax.legend()
    _save(fig, "09_supervised_vs_unsupervised_overlap.png")

    # 10. Anomalies across transaction types (Held-Out Test)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bt = test_breakdown["by_transaction_type"]
    ax.bar([r["type"] for r in bt], [r["anomaly_rate_pct"] for r in bt], color="#8b5cf6")
    ax.set_title(f"Anomaly Rate % by Transaction Type (Held-Out Test — {selected_name})")
    ax.set_ylabel("Anomaly Rate (%)")
    _save(fig, "10_anomalies_by_transaction_type.png")

    # 11. Temporal anomaly patterns
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        [str(r["step"]) for r in temporal_combined],
        [r["anomaly_rate_pct"] for r in temporal_combined],
        color="#0ea5e9",
    )
    ax.set_title("Anomaly Detection Rate Across Simulated Steps (Val + Test)")
    ax.set_xlabel("Simulated Step (Hour)")
    ax.set_ylabel("Flagged Anomaly Rate (%)")
    _save(fig, "11_temporal_anomaly_patterns.png")

    # 12. Training & P95 inference benchmarks
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].barh(names, [r["training_duration_seconds"] for r in comparison_rows], color="#0284c7")
    axes[0].set_title("Training Duration (s)")
    axes[1].barh(
        names,
        [r["inference_benchmark"]["latency_p95_ms"] for r in comparison_rows],
        color="#0d9488",
    )
    axes[1].set_title("Single-Transaction P95 Latency (ms)")
    _save(fig, "12_training_and_inference_benchmarks.png")

    return saved


def run_module5_anomaly_pipeline(
    *,
    config_path: str | Path = "configs/anomaly.yaml",
    root_dir: str | Path = ".",
) -> dict[str, Any]:
    """Execute complete Module 5 unsupervised anomaly detection pipeline."""
    root = Path(root_dir)
    cfg = load_model_config(root / config_path)
    paths = cfg["paths"]
    seed = int(cfg["random_seed"])
    det_cfg = cfg["detectors"]
    thresh_cfg = cfg["thresholding"]

    splits = load_feature_splits(
        feature_manifest_path=paths["feature_manifest"],
        feature_registry_path=paths["feature_registry"],
        preprocessing_path=paths["preprocessing_pipeline"],
        root_dir=root,
        include_unscaled=True,
    )

    anomaly_dir = root / paths["anomaly_dir"]
    reports_dir = root / paths["reports_dir"]
    figures_dir = root / paths["figures_dir"]
    anomaly_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t_total0 = time.perf_counter()

    X_tr_unscaled = (
        splits.unscaled_X_train if splits.unscaled_X_train is not None else splits.X_train
    )
    X_va_unscaled = splits.unscaled_X_val if splits.unscaled_X_val is not None else splits.X_val
    X_te_unscaled = splits.unscaled_X_test if splits.unscaled_X_test is not None else splits.X_test

    # 1. Fit pure unsupervised detectors + label-assisted genuine-only experiment
    trained_outputs: list[TrainedDetectorOutput] = [
        IsolationForestDetector(
            X_train=X_tr_unscaled,
            n_estimators=int(det_cfg["isolation_forest"]["n_estimators"]),
            max_samples=int(det_cfg["isolation_forest"]["max_samples"]),
            contamination=det_cfg["isolation_forest"]["contamination"],
            random_seed=seed,
            n_jobs=int(det_cfg["isolation_forest"]["n_jobs"]),
            label_assisted_novelty=False,
        ),
        LocalOutlierFactorDetector(
            X_train_scaled=splits.X_train,
            n_neighbors=int(det_cfg["local_outlier_factor"]["n_neighbors"]),
            max_train_rows=int(det_cfg["local_outlier_factor"]["max_train_rows"]),
            contamination=det_cfg["local_outlier_factor"]["contamination"],
            random_seed=seed,
            n_jobs=int(det_cfg["local_outlier_factor"]["n_jobs"]),
        ),
        StatisticalAnomalyDetector(
            X_train=X_tr_unscaled,
            clip_z=float(det_cfg["statistical_baseline"]["clip_z"]),
            iqr_scale=float(det_cfg["statistical_baseline"]["iqr_scale"]),
        ),
    ]

    # Genuine-only label-assisted novelty comparison (never mixed into unsupervised winner pool)
    genuine_mask = splits.y_train == 0
    if genuine_mask.any():
        trained_outputs.append(
            IsolationForestDetector(
                X_train=X_tr_unscaled.loc[genuine_mask],
                n_estimators=int(det_cfg["isolation_forest"]["n_estimators"]),
                max_samples=int(det_cfg["isolation_forest"]["max_samples"]),
                contamination=det_cfg["isolation_forest"]["contamination"],
                random_seed=seed,
                n_jobs=int(det_cfg["isolation_forest"]["n_jobs"]),
                label_assisted_novelty=True,
            )
        )

    cost_fp = float(thresh_cfg["cost_fp"])
    cost_fn = float(thresh_cfg["cost_fn"])
    pcts = tuple(float(p) for p in thresh_cfg["training_percentiles"])
    max_alert_rate_pct = float(thresh_cfg["max_alert_rate_pct"])

    comparison_rows: list[dict[str, Any]] = []
    detector_bundles: dict[str, dict[str, Any]] = {}
    curves_by_detector: dict[str, dict[str, list[dict[str, float]]]] = {}

    for det_out in trained_outputs:
        X_tr_in = splits.X_train if det_out.requires_scaling else X_tr_unscaled
        X_va_in = splits.X_val if det_out.requires_scaling else X_va_unscaled
        X_te_in = splits.X_test if det_out.requires_scaling else X_te_unscaled

        wrapper = BaseAnomalyDetector(
            detector_key=det_out.detector_key, estimator=det_out.estimator
        )
        raw_tr = wrapper.score_raw(X_tr_in.to_numpy(dtype=np.float32))
        raw_va = wrapper.score_raw(X_va_in.to_numpy(dtype=np.float32))

        normalizer = ScoreNormalizer().fit(raw_tr)
        norm_tr = normalizer.transform(raw_tr)
        norm_va = normalizer.transform(raw_va)

        # Evaluate at Training P99 baseline cutoff cleanly without test leakage
        p99_cutoff = float(normalizer.train_p99_ or 99.0)
        val_m = compute_classification_metrics(
            splits.y_val,
            np.clip(norm_va / 100.0, 0.0, 1.0),
            threshold=float(np.clip(p99_cutoff / 100.0, 0.0, 1.0)),
            cost_fp=cost_fp,
            cost_fn=cost_fn,
        )
        lat_bench = _measure_detector_latency(wrapper, normalizer, X_va_in)

        meta = _save_anomaly_artifact(
            detector_id=det_out.detector_id,
            estimator=det_out.estimator,
            normalizer=normalizer,
            anomaly_dir=anomaly_dir,
            metadata={
                "detector_version": "v1",
                "detector_key": det_out.detector_key,
                "display_name": det_out.display_name,
                "label_assisted_novelty": det_out.label_assisted_novelty,
                "requires_scaling": det_out.requires_scaling,
                "hyperparameters": det_out.hyperparameters,
                "random_seed": seed,
                "train_rows_used": det_out.train_rows_used,
                "feature_version": splits.feature_manifest["feature_version"],
                "dataset_version": splits.feature_manifest["dataset_version"],
                "feature_names_ordered": list(X_tr_in.columns),
                "preprocessing_artifact": paths["preprocessing_pipeline"],
                "selected_threshold": p99_cutoff,
                "training_duration_seconds": det_out.training_duration_seconds,
                "validation_metrics_at_train_p99": val_m,
                "inference_benchmark": lat_bench,
            },
        )

        row_entry = {
            "detector_id": det_out.detector_id,
            "detector_key": det_out.detector_key,
            "display_name": det_out.display_name,
            "label_assisted_novelty": det_out.label_assisted_novelty,
            "requires_scaling": det_out.requires_scaling,
            "train_rows_used": det_out.train_rows_used,
            "training_duration_seconds": det_out.training_duration_seconds,
            "artifact_size_mb": meta["artifact_size_mb"],
            "default_train_p99_threshold": p99_cutoff,
            "validation_metrics": val_m,
            "inference_benchmark": lat_bench,
        }
        comparison_rows.append(row_entry)
        detector_bundles[det_out.detector_id] = {
            "det_out": det_out,
            "wrapper": wrapper,
            "normalizer": normalizer,
            "norm_tr": norm_tr,
            "norm_va": norm_va,
            "X_tr": X_tr_in,
            "X_va": X_va_in,
            "X_te": X_te_in,
            "row": row_entry,
        }
        curves_by_detector[det_out.display_name] = sample_pr_roc_curves(
            splits.y_val, np.clip(norm_va / 100.0, 0.0, 1.0)
        )
        print(
            f"[Module 5] Fitted {det_out.detector_id} in {det_out.training_duration_seconds}s "
            f"(Val PR-AUC={val_m['pr_auc']:.4f}, ROC-AUC={val_m['roc_auc']:.4f})",
            flush=True,
        )

    # 2. Select winning PURELY UNSUPERVISED detector strictly by Validation PR-AUC
    unsupervised_rows = [r for r in comparison_rows if not r["label_assisted_novelty"]]
    winner_row = max(
        unsupervised_rows,
        key=lambda r: (r["validation_metrics"]["pr_auc"], r["validation_metrics"]["roc_auc"]),
    )
    winner_id = winner_row["detector_id"]
    w_bundle = detector_bundles[winner_id]

    # 3. Feature-group comparison using Isolation Forest on Validation
    fg_rows: list[dict[str, Any]] = []
    for grp_name in cfg["feature_groups"]["comparison_groups"]:
        if grp_name not in splits.feature_registry.get("groups", {}):
            continue
        cols = get_group_columns(splits.feature_registry, grp_name)
        fg_out = IsolationForestDetector(
            X_train=X_tr_unscaled[cols],
            n_estimators=int(det_cfg["isolation_forest"]["n_estimators"]),
            max_samples=int(det_cfg["isolation_forest"]["max_samples"]),
            contamination=det_cfg["isolation_forest"]["contamination"],
            random_seed=seed,
            n_jobs=int(det_cfg["isolation_forest"]["n_jobs"]),
        )
        fg_wrap = BaseAnomalyDetector(detector_key="isolation_forest", estimator=fg_out.estimator)
        fg_norm = ScoreNormalizer().fit(
            fg_wrap.score_raw(X_tr_unscaled[cols].to_numpy(dtype=np.float32))
        )
        fg_va_scores = fg_norm.transform(
            fg_wrap.score_raw(X_va_unscaled[cols].to_numpy(dtype=np.float32))
        )
        fg_m = compute_classification_metrics(
            splits.y_val,
            np.clip(fg_va_scores / 100.0, 0.0, 1.0),
            threshold=float(np.clip((fg_norm.train_p99_ or 99.0) / 100.0, 0.0, 1.0)),
            cost_fp=cost_fp,
            cost_fn=cost_fn,
        )
        fg_rows.append(
            {
                "group_name": grp_name,
                "feature_count": len(cols),
                "training_duration_seconds": fg_out.training_duration_seconds,
                "validation_pr_auc": fg_m["pr_auc"],
                "validation_roc_auc": fg_m["roc_auc"],
                "validation_f1_at_p99": fg_m["f1_score"],
                "validation_fpr_at_p99": fg_m["fpr"],
            }
        )

    # 4. Threshold optimization strictly on Validation normalized scores (never Test)
    thresh_report = analyze_anomaly_thresholds(
        train_norm_scores=w_bundle["norm_tr"],
        val_norm_scores=w_bundle["norm_va"],
        y_val=splits.y_val,
        training_percentiles=pcts,
        max_alert_rate_pct=max_alert_rate_pct,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )
    frozen_threshold = float(thresh_report["selected_threshold"])

    val_metrics_final = compute_classification_metrics(
        splits.y_val,
        np.clip(w_bundle["norm_va"] / 100.0, 0.0, 1.0),
        threshold=float(np.clip(frozen_threshold / 100.0, 0.0, 1.0)),
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )
    val_flags = (w_bundle["norm_va"] >= frozen_threshold).astype(np.int8)
    val_dist = _score_distribution_stats(w_bundle["norm_va"], splits.y_val)
    val_breakdown = _build_anomaly_type_and_step_breakdown(
        unscaled_X=X_va_unscaled,
        meta_df=splits.meta_val,
        norm_scores=w_bundle["norm_va"],
        flags=val_flags,
        y_true=splits.y_val,
    )

    # 5. SINGLE HELD-OUT TEST EVALUATION ON FROZEN DETECTOR + FROZEN THRESHOLD
    raw_te = w_bundle["wrapper"].score_raw(w_bundle["X_te"].to_numpy(dtype=np.float32))
    norm_te = w_bundle["normalizer"].transform(raw_te)
    test_metrics_final = compute_classification_metrics(
        splits.y_test,
        np.clip(norm_te / 100.0, 0.0, 1.0),
        threshold=float(np.clip(frozen_threshold / 100.0, 0.0, 1.0)),
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )
    test_flags = (norm_te >= frozen_threshold).astype(np.int8)
    test_dist = _score_distribution_stats(norm_te, splits.y_test)
    test_breakdown = _build_anomaly_type_and_step_breakdown(
        unscaled_X=X_te_unscaled,
        meta_df=splits.meta_test,
        norm_scores=norm_te,
        flags=test_flags,
        y_true=splits.y_test,
    )
    test_latency = _measure_detector_latency(
        w_bundle["wrapper"], w_bundle["normalizer"], w_bundle["X_te"]
    )

    # 6. Supervised (M4) vs Unsupervised (M5) Overlap Comparison on identical splits
    sup_dir = root / paths["supervised_model_dir"]
    overlap_val: dict[str, Any] | None = None
    overlap_test: dict[str, Any] | None = None
    supervised_ref: dict[str, Any] = {"available": False}
    if (sup_dir / "model.joblib").exists() and (sup_dir / "metadata.json").exists():
        sup_pred = FraudModelPredictor.from_artifact_dir(sup_dir, verify_checksum=True)
        sup_va_df = splits.X_val if sup_pred.requires_scaling else X_va_unscaled
        sup_te_df = splits.X_test if sup_pred.requires_scaling else X_te_unscaled
        if all(c in sup_va_df.columns for c in sup_pred.feature_names):
            sup_va_out = sup_pred.predict_batch(sup_va_df)
            sup_te_out = sup_pred.predict_batch(sup_te_df)
            overlap_val = _compute_overlap_comparison(
                y_true=splits.y_val,
                sup_pred=sup_va_out["predicted_label"].to_numpy(),
                anom_pred=val_flags,
                split_name="validation",
            )
            overlap_test = _compute_overlap_comparison(
                y_true=splits.y_test,
                sup_pred=sup_te_out["predicted_label"].to_numpy(),
                anom_pred=test_flags,
                split_name="test",
            )
            supervised_ref = {
                "available": True,
                "model_id": sup_pred.model_id,
                "display_name": sup_pred.metadata.get("display_name"),
                "threshold": sup_pred.threshold,
            }

    # 7. Controlled synthetic novel behavior scenarios (strictly tagged is_synthetic=True)
    novel_behavior = _run_synthetic_novel_behavior_tests(
        root=root,
        splits=splits,
        wrapper=w_bundle["wrapper"],
        normalizer=w_bundle["normalizer"],
        threshold=frozen_threshold,
        requires_scaling=w_bundle["det_out"].requires_scaling,
        feature_cols=list(w_bundle["X_tr"].columns),
        prep_path_str=paths["preprocessing_pipeline"],
    )

    total_elapsed = round(time.perf_counter() - t_total0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Freeze selected_anomaly_v1
    selected_meta = _save_anomaly_artifact(
        detector_id="selected_anomaly_v1",
        estimator=w_bundle["det_out"].estimator,
        normalizer=w_bundle["normalizer"],
        anomaly_dir=anomaly_dir,
        metadata={
            "detector_version": "v1",
            "source_detector_id": winner_id,
            "detector_key": winner_row["detector_key"],
            "display_name": winner_row["display_name"],
            "requires_scaling": winner_row["requires_scaling"],
            "hyperparameters": w_bundle["det_out"].hyperparameters,
            "random_seed": seed,
            "feature_version": splits.feature_manifest["feature_version"],
            "dataset_version": splits.feature_manifest["dataset_version"],
            "feature_names_ordered": list(w_bundle["X_tr"].columns),
            "preprocessing_artifact": paths["preprocessing_pipeline"],
            "selected_threshold": frozen_threshold,
            "training_duration_seconds": winner_row["training_duration_seconds"],
            "validation_metrics": val_metrics_final,
            "test_metrics": test_metrics_final,
            "inference_benchmark": test_latency,
        },
    )

    temporal_combined = val_breakdown["by_step"] + test_breakdown["by_step"]
    figs = _render_anomaly_visualizations(
        figures_dir=figures_dir,
        comparison_rows=comparison_rows,
        curves_by_detector=curves_by_detector,
        selected_name=winner_row["display_name"],
        val_scores=w_bundle["norm_va"],
        y_val=splits.y_val,
        val_cm=val_metrics_final["confusion_matrix"],
        test_cm=test_metrics_final["confusion_matrix"],
        threshold_report=thresh_report,
        overlap_val=overlap_val,
        overlap_test=overlap_test,
        test_breakdown=test_breakdown,
        temporal_combined=temporal_combined,
    )

    limitations = [
        (
            "Anomaly detection flags statistical unusualness, NOT confirmed fraud; "
            "benign unusual events create false positives."
        ),
        (
            "Evaluating unsupervised anomaly scores against fraud labels understates genuine "
            "outlier utility and overstates missed fraud on normal-looking fraud."
        ),
        (
            "PaySim is a simulated mobile-money dataset; lightweight validation (step 13) "
            "and test (step 14) span 1 simulated hour each."
        ),
        (
            "Normalized anomaly scores (0-100) represent training-fitted percentile scale, "
            "NOT calibrated fraud probabilities."
        ),
    ]

    registry_payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "profile": cfg["profile"],
        "dataset_version": splits.feature_manifest["dataset_version"],
        "feature_version": splits.feature_manifest["feature_version"],
        "selected_detector_id": "selected_anomaly_v1",
        "selected_candidate_id": winner_id,
        "detectors": comparison_rows,
        "selected_detector": selected_meta,
    }
    (anomaly_dir / "registry.json").write_text(
        json.dumps(registry_payload, indent=2), encoding="utf-8"
    )

    comparison_payload = {
        "dataset_version": splits.feature_manifest["dataset_version"],
        "feature_version": splits.feature_manifest["feature_version"],
        "selection_criterion": "Highest validation PR-AUC among purely unsupervised detectors.",
        "selected_candidate_id": winner_id,
        "selected_detector": selected_meta,
        "detectors": comparison_rows,
        "validation_curves": curves_by_detector,
        "feature_group_comparison": fg_rows,
    }
    (reports_dir / "detector_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )

    distributions_payload = {
        "detector_id": "selected_anomaly_v1",
        "display_name": winner_row["display_name"],
        "score_disclaimer": (
            "Normalized anomaly scores (0-100) measure training-fitted abnormality index, "
            "NOT calibrated fraud probabilities (90/100 != 90% fraud probability)."
        ),
        "validation": val_dist,
        "test": test_dist,
    }
    (reports_dir / "score_distributions.json").write_text(
        json.dumps(distributions_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "threshold_analysis.json").write_text(
        json.dumps(thresh_report, indent=2), encoding="utf-8"
    )

    overlap_payload = {
        "supervised_model": supervised_ref,
        "anomaly_detector": {
            "detector_id": "selected_anomaly_v1",
            "display_name": winner_row["display_name"],
            "threshold": frozen_threshold,
        },
        "validation": overlap_val,
        "test": overlap_test,
    }
    (reports_dir / "supervised_vs_unsupervised.json").write_text(
        json.dumps(overlap_payload, indent=2), encoding="utf-8"
    )

    eval_payload = {
        "profile": cfg["profile"],
        "total_pipeline_duration_seconds": total_elapsed,
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "split_sizes": {
            "train": int(len(splits.y_train)),
            "validation": int(len(splits.y_val)),
            "test": int(len(splits.y_test)),
        },
        "selected_detector": selected_meta,
        "validation_breakdown": val_breakdown,
        "test_breakdown": test_breakdown,
        "novel_behavior_experiments": novel_behavior,
        "limitations": limitations,
        "figures": figs,
        "measured_at_utc": datetime.now(UTC).isoformat(),
    }
    (reports_dir / "anomaly_evaluation.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )

    return {
        "registry": registry_payload,
        "comparison": comparison_payload,
        "distributions": distributions_payload,
        "threshold": thresh_report,
        "supervised_vs_unsupervised": overlap_payload,
        "evaluation": eval_payload,
    }
