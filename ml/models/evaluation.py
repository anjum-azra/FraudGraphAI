"""End-to-end Module 4 supervised training, ablation, calibration, threshold, and error pipeline."""

from __future__ import annotations

import json
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.models.calibration import evaluate_calibration_methods  # noqa: E402
from ml.models.data_loader import (  # noqa: E402
    LoadedFeatureSplits,
    get_group_columns,
    load_feature_splits,
    load_model_config,
)
from ml.models.metrics import compute_classification_metrics, sample_pr_roc_curves  # noqa: E402
from ml.models.thresholding import optimize_decision_threshold  # noqa: E402
from ml.models.trainers import save_model_artifact, train_candidate_model  # noqa: E402


def _measure_inference_latency(
    estimator: Any,
    X_sample: pd.DataFrame,
    *,
    n_single: int = 200,
) -> dict[str, Any]:
    """Measure batch throughput and single-record P50/P95/P99 latency."""
    X_arr = X_sample.to_numpy(dtype=np.float32)
    t_b0 = time.perf_counter()
    _ = estimator.predict_proba(X_arr)
    batch_sec = max(time.perf_counter() - t_b0, 1e-6)

    single_times: list[float] = []
    limit = min(n_single, len(X_arr))
    for i in range(limit):
        row = X_arr[i : i + 1]
        t0 = time.perf_counter()
        _ = estimator.predict_proba(row)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    arr_ms = np.array(single_times, dtype=np.float64) if single_times else np.array([0.0])
    return {
        "batch_rows": int(len(X_arr)),
        "batch_duration_ms": round(batch_sec * 1000.0, 3),
        "batch_throughput_tx_per_sec": round(len(X_arr) / batch_sec, 2),
        "single_samples": limit,
        "latency_p50_ms": round(float(np.percentile(arr_ms, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(arr_ms, 99)), 4),
    }


def _build_error_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    unscaled_X: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    split_label: str,
) -> dict[str, Any]:
    """Analyze false positives and false negatives across types, amounts, cold-start, and steps."""
    y_t = np.asarray(y_true, dtype=np.int8)
    y_p = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_p >= threshold).astype(np.int8)

    fp_mask = (y_pred == 1) & (y_t == 0)
    fn_mask = (y_pred == 0) & (y_t == 1)
    tp_mask = (y_pred == 1) & (y_t == 1)

    # Recover type label from one-hot columns
    type_cols = [c for c in unscaled_X.columns if c.startswith("type_")]
    tx_types = np.full(len(unscaled_X), "UNKNOWN", dtype=object)
    for col in type_cols:
        t_name = col.removeprefix("type_")
        mask = unscaled_X[col].to_numpy() > 0.5
        tx_types[mask] = t_name

    by_type: list[dict[str, Any]] = []
    for t_name in sorted(set(tx_types.tolist())):
        m = tx_types == t_name
        by_type.append(
            {
                "type": t_name,
                "total": int(m.sum()),
                "actual_fraud": int(y_t[m].sum()),
                "tp": int(tp_mask[m].sum()),
                "fp": int(fp_mask[m].sum()),
                "fn": int(fn_mask[m].sum()),
            }
        )

    amounts = (
        unscaled_X["transaction_amount"].to_numpy(dtype=np.float64)
        if "transaction_amount" in unscaled_X.columns
        else np.zeros(len(unscaled_X))
    )
    bins = [0.0, 10_000.0, 100_000.0, 500_000.0, float("inf")]
    labels = ["<=10k", "10k-100k", "100k-500k", ">500k"]
    amt_buckets = pd.cut(amounts, bins=bins, labels=labels, include_lowest=True)
    by_amount: list[dict[str, Any]] = []
    for lbl in labels:
        m = np.asarray(amt_buckets == lbl, dtype=bool)
        by_amount.append(
            {
                "bucket": lbl,
                "total": int(m.sum()),
                "actual_fraud": int(y_t[m].sum()),
                "tp": int(tp_mask[m].sum()),
                "fp": int(fp_mask[m].sum()),
                "fn": int(fn_mask[m].sum()),
            }
        )

    dest_cs = (
        unscaled_X["destination_cold_start_flag"].to_numpy() > 0.5
        if "destination_cold_start_flag" in unscaled_X.columns
        else np.zeros(len(unscaled_X), dtype=bool)
    )
    cold_start_errors = {
        "destination_cold_start_fp": int((fp_mask & dest_cs).sum()),
        "destination_cold_start_fn": int((fn_mask & dest_cs).sum()),
        "destination_warm_start_fp": int((fp_mask & (~dest_cs)).sum()),
        "destination_warm_start_fn": int((fn_mask & (~dest_cs)).sum()),
    }

    steps = meta_df["step"].to_numpy() if "step" in meta_df.columns else np.ones(len(y_t))
    by_step: list[dict[str, Any]] = []
    for s in sorted(set(steps.tolist())):
        m = steps == s
        by_step.append(
            {
                "step": int(s),
                "total": int(m.sum()),
                "actual_fraud": int(y_t[m].sum()),
                "fp": int(fp_mask[m].sum()),
                "fn": int(fn_mask[m].sum()),
            }
        )

    return {
        "split": split_label,
        "threshold": threshold,
        "total_rows": int(len(y_t)),
        "tp_count": int(tp_mask.sum()),
        "fp_count": int(fp_mask.sum()),
        "fn_count": int(fn_mask.sum()),
        "fp_mean_prob": round(float(y_p[fp_mask].mean()), 4) if fp_mask.any() else 0.0,
        "fn_mean_prob": round(float(y_p[fn_mask].mean()), 4) if fn_mask.any() else 0.0,
        "by_transaction_type": by_type,
        "by_amount_bucket": by_amount,
        "cold_start_breakdown": cold_start_errors,
        "by_step": by_step,
        "limitations": [
            (
                "PaySim is a simulated mobile-money dataset; error patterns do not "
                "automatically transfer to live banking traffic."
            ),
            (
                "Val and test splits in lightweight profile each cover 1 simulated "
                "hour step (step 13 and step 14)."
            ),
        ],
    }


def _render_model_visualizations(
    *,
    figures_dir: Path,
    comparison_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    curves_by_model: dict[str, dict[str, list[dict[str, float]]]],
    threshold_report: dict[str, Any],
    calibration_report: dict[str, Any],
    val_cm: dict[str, int],
    test_cm: dict[str, int],
    val_error_report: dict[str, Any],
    selected_model_name: str,
) -> list[str]:
    """Render all 10 required Module 4 visualizations from real experiment outputs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        p = figures_dir / filename
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # 1. Model performance comparison (Validation PR-AUC & ROC-AUC)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [r["display_name"] for r in comparison_rows]
    pr_vals = [r["validation_metrics"]["pr_auc"] for r in comparison_rows]
    roc_vals = [r["validation_metrics"]["roc_auc"] for r in comparison_rows]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, pr_vals, width=w, label="PR-AUC (Val)", color="#2563eb")
    ax.bar(x + w / 2, roc_vals, width=w, label="ROC-AUC (Val)", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison (Validation Split)")
    ax.set_ylabel("Score")
    ax.legend()
    _save(fig, "01_model_performance_comparison.png")

    # 2. Precision-Recall curves (Validation)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m_name, crv in curves_by_model.items():
        pts = crv.get("pr_curve", [])
        if pts:
            ax.plot([p["recall"] for p in pts], [p["precision"] for p in pts], label=m_name)
    ax.set_title("Precision-Recall Curves (Validation Split)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    _save(fig, "02_precision_recall_curves.png")

    # 3. ROC curves (Validation)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m_name, crv in curves_by_model.items():
        pts = crv.get("roc_curve", [])
        if pts:
            ax.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], label=m_name)
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Random")
    ax.set_title("ROC Curves (Validation Split)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)
    _save(fig, "03_roc_curves.png")

    # 4. Confusion matrices (Validation vs Held-Out Test)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, cm_dict, lbl in (
        (axes[0], val_cm, "Validation"),
        (axes[1], test_cm, "Held-Out Test"),
    ):
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Genuine", "Pred Fraud"],
            yticklabels=["Actual Genuine", "Actual Fraud"],
        )
        ax.set_title(f"{selected_model_name}\nConfusion Matrix ({lbl})")
    _save(fig, "04_confusion_matrices.png")

    # 5. Threshold vs Precision and Recall (Validation)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sweep = threshold_report["sweep"]
    taus = [s["threshold"] for s in sweep]
    ax.plot(taus, [s["precision"] for s in sweep], label="Precision", color="#2563eb")
    ax.plot(taus, [s["recall"] for s in sweep], label="Recall", color="#dc2626")
    ax.plot(taus, [s["f1_score"] for s in sweep], label="F1-Score", color="#16a34a")
    ax.axvline(
        threshold_report["selected_threshold"],
        linestyle="--",
        color="#0f172a",
        label="Selected Threshold",
    )
    ax.set_title(f"Threshold vs. Precision / Recall (Validation — {selected_model_name})")
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Metric Value")
    ax.legend()
    _save(fig, "05_threshold_precision_recall.png")

    # 6. Calibration curves (Validation)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect Calibration")
    for m_name, m_data in calibration_report["methods"].items():
        bins = m_data["reliability_bins"]
        if bins:
            ax.plot(
                [b["mean_predicted"] for b in bins],
                [b["fraction_positive"] for b in bins],
                "o-",
                label=f"{m_name} (Brier={m_data['brier_score']:.5f})",
            )
    ax.set_title(f"Probability Calibration Curves (Validation — {selected_model_name})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.legend(fontsize=8)
    _save(fig, "06_calibration_curves.png")

    # 7. Feature-group ablation results (Validation PR-AUC)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    g_names = [r["group_name"] for r in ablation_rows]
    g_pr = [r["validation_pr_auc"] for r in ablation_rows]
    ax.barh(g_names, g_pr, color="#4f46e5")
    ax.set_xlim(0, 1.05)
    ax.set_title("Feature-Group Ablation Comparison (Validation PR-AUC)")
    ax.set_xlabel("Validation PR-AUC")
    _save(fig, "07_feature_group_ablation.png")

    # 8. FP & FN error distributions by transaction type (Validation)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    by_t = val_error_report["by_transaction_type"]
    t_lbls = [r["type"] for r in by_t]
    tx = np.arange(len(t_lbls))
    ax.bar(tx - 0.18, [r["fp"] for r in by_t], width=0.36, label="False Positives", color="#f59e0b")
    ax.bar(tx + 0.18, [r["fn"] for r in by_t], width=0.36, label="False Negatives", color="#dc2626")
    ax.set_xticks(tx)
    ax.set_xticklabels(t_lbls)
    ax.set_title(f"Validation FP & FN Errors by Transaction Type ({selected_model_name})")
    ax.set_ylabel("Error Count")
    ax.legend()
    _save(fig, "08_error_distribution_by_type.png")

    # 9. Training duration comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(names, [r["training_duration_seconds"] for r in comparison_rows], color="#0284c7")
    ax.set_title("Model Training Duration Comparison (Lightweight CPU)")
    ax.set_xlabel("Training Duration (seconds)")
    _save(fig, "09_training_duration_comparison.png")

    # 10. Prediction latency comparison (P95 single-tx ms)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(
        names,
        [r["inference_benchmark"]["latency_p95_ms"] for r in comparison_rows],
        color="#059669",
    )
    ax.set_title("Single-Transaction Inference Latency (P95 ms)")
    ax.set_xlabel("Latency (ms)")
    _save(fig, "10_prediction_latency_comparison.png")

    return saved


def run_module4_training_pipeline(
    *,
    config_path: str | Path = "configs/models.yaml",
    models_filter: list[str] | None = None,
    root_dir: str | Path = ".",
) -> dict[str, Any]:
    """Execute complete Module 4 supervised training, ablation, calibration, and evaluation."""
    root = Path(root_dir)
    cfg = load_model_config(root / config_path)
    paths = cfg["paths"]
    seed = int(cfg["random_seed"])
    train_cfg = cfg["training"]
    thresh_cfg = cfg["thresholding"]

    splits: LoadedFeatureSplits = load_feature_splits(
        feature_manifest_path=paths["feature_manifest"],
        feature_registry_path=paths["feature_registry"],
        preprocessing_path=paths["preprocessing_pipeline"],
        root_dir=root,
        include_unscaled=True,
    )

    models_dir = root / paths["models_dir"]
    reports_dir = root / paths["reports_dir"]
    figures_dir = root / paths["figures_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    selected_models = models_filter or list(train_cfg["models_to_train"])
    cost_fp = float(thresh_cfg["cost_fp"])
    cost_fn = float(thresh_cfg["cost_fn"])

    tracemalloc.start()
    t_total0 = time.perf_counter()

    # 1. Train & compare candidate models on full feature set (Group D)
    comparison_rows: list[dict[str, Any]] = []
    trained_candidates: dict[str, Any] = {}
    curves_by_model: dict[str, dict[str, list[dict[str, float]]]] = {}

    for m_key in selected_models:
        use_scaled = m_key == "logistic_regression"
        X_tr = (
            splits.X_train
            if use_scaled or splits.unscaled_X_train is None
            else splits.unscaled_X_train
        )
        X_va = (
            splits.X_val if use_scaled or splits.unscaled_X_val is None else splits.unscaled_X_val
        )

        # Weighted (primary) + optional unweighted imbalance comparison
        weight_modes = [True]
        if train_cfg.get("run_unweighted_comparison") and m_key != "dummy":
            weight_modes.append(False)

        for weighted in weight_modes:
            trained = train_candidate_model(
                model_key=m_key,
                X_train=X_tr,
                y_train=splits.y_train,
                use_class_weight=weighted,
                random_seed=seed,
                n_jobs=int(train_cfg["n_jobs"]),
                cv_splits=int(train_cfg["cv_splits"]),
                hpo_n_iter=int(train_cfg["hpo_n_iter"]),
            )
            val_probs = np.clip(
                trained.estimator.predict_proba(X_va.to_numpy(dtype=np.float32))[:, 1], 0.0, 1.0
            )
            val_metrics_05 = compute_classification_metrics(
                splits.y_val, val_probs, threshold=0.5, cost_fp=cost_fp, cost_fn=cost_fn
            )
            lat_bench = _measure_inference_latency(trained.estimator, X_va)

            run_id = f"{m_key}_{'weighted' if weighted else 'unweighted'}_v1"
            meta = save_model_artifact(
                model_id=run_id,
                estimator=trained.estimator,
                models_dir=models_dir,
                metadata={
                    "model_version": "v1",
                    "model_key": m_key,
                    "display_name": trained.display_name,
                    "imbalance_strategy": trained.strategy_note,
                    "requires_scaling": trained.requires_scaling,
                    "best_params": trained.best_params,
                    "random_seed": seed,
                    "feature_version": splits.feature_manifest["feature_version"],
                    "dataset_version": splits.feature_manifest["dataset_version"],
                    "feature_names_ordered": list(X_tr.columns),
                    "preprocessing_artifact": paths["preprocessing_pipeline"],
                    "selected_threshold": 0.5,
                    "calibration_method": "uncalibrated",
                    "training_duration_seconds": trained.training_duration_seconds,
                    "validation_metrics": val_metrics_05,
                    "inference_benchmark": lat_bench,
                },
            )
            row_entry = {
                "model_id": run_id,
                "model_key": m_key,
                "display_name": trained.display_name,
                "imbalance_strategy": trained.strategy_note,
                "requires_scaling": trained.requires_scaling,
                "best_params": trained.best_params,
                "training_duration_seconds": trained.training_duration_seconds,
                "artifact_size_mb": meta["artifact_size_mb"],
                "validation_metrics": val_metrics_05,
                "inference_benchmark": lat_bench,
            }
            comparison_rows.append(row_entry)
            print(
                f"[Module 4] Trained {run_id} in {trained.training_duration_seconds}s "
                f"(Val PR-AUC={val_metrics_05['pr_auc']:.4f})",
                flush=True,
            )
            trained_candidates[run_id] = {
                "trained": trained,
                "val_probs": val_probs,
                "X_tr": X_tr,
                "X_va": X_va,
                "row": row_entry,
            }
            if weighted:
                curves_by_model[trained.display_name] = sample_pr_roc_curves(
                    splits.y_val, val_probs
                )

    # 2. Select winning model strictly from VALIDATION PR-AUC (excluding dummy)
    non_dummy = [r for r in comparison_rows if r["model_key"] != "dummy"]
    winner_row = max(
        non_dummy or comparison_rows,
        key=lambda r: (r["validation_metrics"]["pr_auc"], r["validation_metrics"]["roc_auc"]),
    )
    winner_id = winner_row["model_id"]
    winner_bundle = trained_candidates[winner_id]
    winner_est = winner_bundle["trained"].estimator

    # 3. Feature-group ablation experiments using consistent base model (LightGBM or winning family)
    ablation_base_key = str(cfg["ablation"]["base_model"])
    if ablation_base_key not in selected_models:
        ablation_base_key = winner_row["model_key"]

    ablation_rows: list[dict[str, Any]] = []
    for grp_name in cfg["ablation"]["groups"]:
        cols = get_group_columns(splits.feature_registry, grp_name)
        use_scaled_ab = ablation_base_key == "logistic_regression"
        X_tr_src = (
            splits.X_train
            if use_scaled_ab or splits.unscaled_X_train is None
            else splits.unscaled_X_train
        )
        X_va_src = (
            splits.X_val
            if use_scaled_ab or splits.unscaled_X_val is None
            else splits.unscaled_X_val
        )

        ab_trained = train_candidate_model(
            model_key=ablation_base_key,
            X_train=X_tr_src[cols],
            y_train=splits.y_train,
            use_class_weight=True,
            random_seed=seed,
            n_jobs=int(train_cfg["n_jobs"]),
            cv_splits=int(train_cfg["cv_splits"]),
            hpo_n_iter=min(4, int(train_cfg["hpo_n_iter"])),
        )
        ab_probs = np.clip(
            ab_trained.estimator.predict_proba(X_va_src[cols].to_numpy(dtype=np.float32))[:, 1],
            0.0,
            1.0,
        )
        ab_metrics = compute_classification_metrics(
            splits.y_val, ab_probs, threshold=0.5, cost_fp=cost_fp, cost_fn=cost_fn
        )
        ablation_rows.append(
            {
                "group_name": grp_name,
                "base_model": ablation_base_key,
                "feature_count": len(cols),
                "training_duration_seconds": ab_trained.training_duration_seconds,
                "validation_pr_auc": ab_metrics["pr_auc"],
                "validation_roc_auc": ab_metrics["roc_auc"],
                "validation_f1": ab_metrics["f1_score"],
                "validation_brier": ab_metrics["brier_score"],
            }
        )

    # 4. Probability calibration comparison on winning model (fit strictly inside Train CV)
    X_tr_win = winner_bundle["X_tr"]
    X_va_win = winner_bundle["X_va"]
    X_te_win = (
        splits.X_test
        if winner_row["requires_scaling"] or splits.unscaled_X_test is None
        else splits.unscaled_X_test
    )
    cal_report, cal_models = evaluate_calibration_methods(
        winner_est,
        X_tr_win.to_numpy(dtype=np.float32),
        splits.y_train,
        X_va_win.to_numpy(dtype=np.float32),
        splits.y_val,
        n_bins=int(cfg["calibration"]["n_bins"]),
    )
    chosen_cal_method = cal_report["best_method"]
    final_estimator = cal_models[chosen_cal_method]

    # 5. Decision threshold optimization strictly on Validation probabilities
    val_probs_final = np.clip(
        final_estimator.predict_proba(X_va_win.to_numpy(dtype=np.float32))[:, 1], 0.0, 1.0
    )
    threshold_report = optimize_decision_threshold(
        splits.y_val,
        val_probs_final,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
        grid_steps=int(thresh_cfg["grid_steps"]),
    )
    frozen_threshold = float(threshold_report["selected_threshold"])
    val_metrics_final = compute_classification_metrics(
        splits.y_val, val_probs_final, threshold=frozen_threshold, cost_fp=cost_fp, cost_fn=cost_fn
    )

    # 6. Validation Error Analysis (before looking at Test)
    val_unscaled = splits.unscaled_X_val if splits.unscaled_X_val is not None else splits.X_val
    val_error_report = _build_error_analysis(
        splits.y_val,
        val_probs_final,
        frozen_threshold,
        val_unscaled,
        splits.meta_val,
        split_label="validation",
    )

    # 7. SINGLE FINAL EVALUATION ON HELD-OUT TEST SPLIT (Model, Calibration & Threshold Frozen!)
    test_probs_final = np.clip(
        final_estimator.predict_proba(X_te_win.to_numpy(dtype=np.float32))[:, 1], 0.0, 1.0
    )
    test_metrics_final = compute_classification_metrics(
        splits.y_test,
        test_probs_final,
        threshold=frozen_threshold,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )
    test_curves = sample_pr_roc_curves(splits.y_test, test_probs_final)
    test_unscaled = splits.unscaled_X_test if splits.unscaled_X_test is not None else splits.X_test
    test_error_report = _build_error_analysis(
        splits.y_test,
        test_probs_final,
        frozen_threshold,
        test_unscaled,
        splits.meta_test,
        split_label="test",
    )

    total_elapsed = round(time.perf_counter() - t_total0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Save final frozen selected model artifact
    selected_artifact_meta = save_model_artifact(
        model_id="selected_model_v1",
        estimator=final_estimator,
        models_dir=models_dir,
        metadata={
            "model_version": "v1",
            "source_candidate_id": winner_id,
            "model_key": winner_row["model_key"],
            "display_name": f"{winner_row['display_name']} [{chosen_cal_method}]",
            "imbalance_strategy": winner_row["imbalance_strategy"],
            "requires_scaling": winner_row["requires_scaling"],
            "best_params": winner_row["best_params"],
            "random_seed": seed,
            "feature_version": splits.feature_manifest["feature_version"],
            "dataset_version": splits.feature_manifest["dataset_version"],
            "feature_names_ordered": list(X_tr_win.columns),
            "preprocessing_artifact": paths["preprocessing_pipeline"],
            "calibration_method": chosen_cal_method,
            "selected_threshold": frozen_threshold,
            "training_duration_seconds": winner_row["training_duration_seconds"],
            "validation_metrics": val_metrics_final,
            "test_metrics": test_metrics_final,
            "inference_benchmark": _measure_inference_latency(final_estimator, X_te_win),
        },
    )

    figs = _render_model_visualizations(
        figures_dir=figures_dir,
        comparison_rows=comparison_rows,
        ablation_rows=ablation_rows,
        curves_by_model=curves_by_model,
        threshold_report=threshold_report,
        calibration_report=cal_report,
        val_cm=val_metrics_final["confusion_matrix"],
        test_cm=test_metrics_final["confusion_matrix"],
        val_error_report=val_error_report,
        selected_model_name=selected_artifact_meta["display_name"],
    )

    # Persist lightweight local JSON experiment registry & reports
    registry_payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "profile": cfg["profile"],
        "dataset_version": splits.feature_manifest["dataset_version"],
        "feature_version": splits.feature_manifest["feature_version"],
        "selected_model_id": "selected_model_v1",
        "selected_candidate_id": winner_id,
        "models": comparison_rows,
        "selected_model": selected_artifact_meta,
    }
    (models_dir / "registry.json").write_text(
        json.dumps(registry_payload, indent=2), encoding="utf-8"
    )

    comparison_payload = {
        "dataset_version": splits.feature_manifest["dataset_version"],
        "feature_version": splits.feature_manifest["feature_version"],
        "selection_criterion": (
            "Highest validation PR-AUC (Average Precision); test untouched during selection."
        ),
        "selected_candidate_id": winner_id,
        "selected_model": selected_artifact_meta,
        "models": comparison_rows,
        "validation_curves": curves_by_model,
        "test_curves": test_curves,
    }
    (reports_dir / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "ablation_results.json").write_text(
        json.dumps({"base_model": ablation_base_key, "groups": ablation_rows}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "threshold_analysis.json").write_text(
        json.dumps(threshold_report, indent=2), encoding="utf-8"
    )
    (reports_dir / "calibration_report.json").write_text(
        json.dumps(cal_report, indent=2), encoding="utf-8"
    )
    (reports_dir / "error_analysis.json").write_text(
        json.dumps({"validation": val_error_report, "test": test_error_report}, indent=2),
        encoding="utf-8",
    )
    benchmarks_payload = {
        "profile": cfg["profile"],
        "total_pipeline_duration_seconds": total_elapsed,
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "split_sizes": {
            "train": int(len(splits.y_train)),
            "validation": int(len(splits.y_val)),
            "test": int(len(splits.y_test)),
        },
        "models": [
            {
                "model_id": r["model_id"],
                "display_name": r["display_name"],
                "training_duration_seconds": r["training_duration_seconds"],
                "artifact_size_mb": r["artifact_size_mb"],
                **r["inference_benchmark"],
            }
            for r in comparison_rows
        ],
        "selected_model_test_latency": selected_artifact_meta["inference_benchmark"],
        "figures": figs,
        "measured_at_utc": datetime.now(UTC).isoformat(),
    }
    (reports_dir / "inference_benchmarks.json").write_text(
        json.dumps(benchmarks_payload, indent=2), encoding="utf-8"
    )

    return {
        "registry": registry_payload,
        "comparison": comparison_payload,
        "ablation": ablation_rows,
        "threshold": threshold_report,
        "calibration": cal_report,
        "error_analysis": {"validation": val_error_report, "test": test_error_report},
        "benchmarks": benchmarks_payload,
    }
