"""Automated unit and integration tests for Module 4 supervised ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml.features.preprocessing import FeaturePreprocessor
from ml.models.calibration import evaluate_calibration_methods
from ml.models.data_loader import FORBIDDEN_INPUT_COLUMNS, load_feature_splits
from ml.models.evaluation import run_module4_training_pipeline
from ml.models.metrics import compute_classification_metrics
from ml.models.predictor import FeatureSchemaError, FraudModelPredictor
from ml.models.thresholding import optimize_decision_threshold
from ml.models.trainers import (
    compute_scale_pos_weight,
    save_model_artifact,
    train_candidate_model,
)


def _make_synthetic_splits(
    tmp_path: Path,
    *,
    flip_test_labels: bool = False,
) -> Path:
    """Create a deterministic mini chronological parquet + preprocessing workspace."""
    rng = np.random.default_rng(42)
    fdir = tmp_path / "data" / "processed" / "features" / "v1"
    pdir = tmp_path / "artifacts" / "preprocessing"
    cdir = tmp_path / "configs"
    fdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    cols = [
        "transaction_amount",
        "origin_balance_before",
        "simulated_step",
        "origin_previous_transaction_count",
        "previous_pair_transaction_count",
    ]

    def _build_split(n: int, step_start: int, step_end: int, invert: bool = False):
        steps = np.linspace(step_start, step_end, n, dtype=np.int32)
        amt = rng.normal(loc=100.0, scale=40.0, size=n)
        bal = rng.normal(loc=200.0, scale=50.0, size=n)
        hist = rng.integers(0, 5, size=n).astype(float)
        pair = rng.integers(0, 2, size=n).astype(float)
        logits = 0.04 * (amt - 130.0) - 0.02 * (bal - 180.0)
        y = (logits > 0.25).astype(np.int8)
        # Ensure at least 6 positives & negatives exist
        y[:6] = 1
        y[-6:] = 0
        if invert:
            y = 1 - y
        df_feat = pd.DataFrame(
            {
                "transaction_amount": amt,
                "origin_balance_before": bal,
                "simulated_step": steps.astype(float),
                "origin_previous_transaction_count": hist,
                "previous_pair_transaction_count": pair,
            }
        )
        df_meta = pd.DataFrame({"step": steps, "isFraud": y, "tx_id": np.arange(n)})
        return df_feat, df_meta

    X_tr_raw, m_tr = _build_split(120, 1, 6)
    X_va_raw, m_va = _build_split(60, 7, 9)
    X_te_raw, m_te = _build_split(60, 10, 12, invert=flip_test_labels)

    # Fit preprocessor strictly on train split
    prep = FeaturePreprocessor(numeric_columns=cols, scale_numeric=True)
    raw_types_tr = pd.Series(["TRANSFER"] * len(X_tr_raw))
    raw_types_va = pd.Series(["TRANSFER"] * len(X_va_raw))
    raw_types_te = pd.Series(["TRANSFER"] * len(X_te_raw))
    prep.fit(X_tr_raw, raw_types_tr)
    X_tr_s = prep.transform(X_tr_raw, raw_types_tr, apply_scaling=True)
    X_va_s = prep.transform(X_va_raw, raw_types_va, apply_scaling=True)
    X_te_s = prep.transform(X_te_raw, raw_types_te, apply_scaling=True)
    prep.save_artifacts(pdir)

    X_tr_s.to_parquet(fdir / "train.parquet", index=False)
    X_va_s.to_parquet(fdir / "validation.parquet", index=False)
    X_te_s.to_parquet(fdir / "test.parquet", index=False)
    m_tr.to_parquet(fdir / "train_metadata.parquet", index=False)
    m_va.to_parquet(fdir / "validation_metadata.parquet", index=False)
    m_te.to_parquet(fdir / "test_metadata.parquet", index=False)

    manifest = {
        "feature_version": "v1",
        "dataset_version": "test-fixture-v1",
        "paths": {
            "train_features": "data/processed/features/v1/train.parquet",
            "validation_features": "data/processed/features/v1/validation.parquet",
            "test_features": "data/processed/features/v1/test.parquet",
            "train_metadata": "data/processed/features/v1/train_metadata.parquet",
            "validation_metadata": "data/processed/features/v1/validation_metadata.parquet",
            "test_metadata": "data/processed/features/v1/test_metadata.parquet",
        },
        "artifacts": {
            "preprocessing_pipeline": "artifacts/preprocessing/preprocessing_pipeline.joblib",
        },
    }
    registry = {
        "version": "v1",
        "groups": {
            "A_transaction_baseline": {"features": ["transaction_amount", "origin_balance_before"]},
            "B_transaction_and_temporal": {
                "features": ["transaction_amount", "origin_balance_before", "simulated_step"]
            },
            "C_behavioral_enhanced": {
                "features": [
                    "transaction_amount",
                    "origin_balance_before",
                    "simulated_step",
                    "origin_previous_transaction_count",
                ]
            },
            "D_relationship_enhanced": {"features": list(X_tr_s.columns)},
        },
    }
    (fdir / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (fdir / "feature_registry.json").write_text(json.dumps(registry), encoding="utf-8")

    cfg = {
        "random_seed": 42,
        "profile": "test-fixture",
        "paths": {
            "feature_manifest": "data/processed/features/v1/feature_manifest.json",
            "feature_registry": "data/processed/features/v1/feature_registry.json",
            "preprocessing_pipeline": "artifacts/preprocessing/preprocessing_pipeline.joblib",
            "models_dir": "artifacts/models",
            "reports_dir": "reports/models",
            "figures_dir": "reports/models/figures",
        },
        "training": {
            "n_jobs": 1,
            "cv_splits": 2,
            "hpo_n_iter": 2,
            "models_to_train": [
                "dummy",
                "logistic_regression",
                "random_forest",
                "xgboost",
                "lightgbm",
            ],
            "run_unweighted_comparison": False,
        },
        "ablation": {
            "base_model": "lightgbm",
            "groups": ["A_transaction_baseline", "D_relationship_enhanced"],
        },
        "thresholding": {"cost_fp": 1.0, "cost_fn": 25.0, "grid_steps": 19},
        "calibration": {"methods": ["uncalibrated", "sigmoid", "isotonic"], "n_bins": 5},
    }
    cfg_path = cdir / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_class_weight_and_metrics_calculations() -> None:
    """Verify training class-weight math and confusion/PR/ROC metrics."""
    y_train = np.array([0, 0, 0, 0, 1], dtype=np.int8)
    assert compute_scale_pos_weight(y_train) == 4.0

    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    y_prob = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)
    metrics = compute_classification_metrics(
        y_true, y_prob, threshold=0.5, cost_fp=1.0, cost_fn=25.0
    )
    assert metrics["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert metrics["pr_auc"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["fpr"] == 0.0
    assert metrics["expected_cost_loss"] == 0.0


def test_forbidden_columns_and_chronological_violation_rejected(tmp_path: Path) -> None:
    """Loading leaked columns or overlapping chronological steps must fail immediately."""
    _make_synthetic_splits(tmp_path)
    tr_path = tmp_path / "data" / "processed" / "features" / "v1" / "train.parquet"
    df_leaked = pd.read_parquet(tr_path)
    df_leaked["isFraud"] = 0
    df_leaked.to_parquet(tr_path, index=False)

    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        load_feature_splits(root_dir=tmp_path)

    # Restore clean features and break chronology between train and validation
    _make_synthetic_splits(tmp_path)
    meta_va_path = (
        tmp_path / "data" / "processed" / "features" / "v1" / "validation_metadata.parquet"
    )
    m_va = pd.read_parquet(meta_va_path)
    m_va["step"] = 1
    m_va.to_parquet(meta_va_path, index=False)

    with pytest.raises(ValueError, match="Chronological violation"):
        load_feature_splits(root_dir=tmp_path)


def test_all_model_families_train_and_predict_valid_probabilities(tmp_path: Path) -> None:
    """Every supported model family trains on deterministic splits and returns [0, 1] probs."""
    _make_synthetic_splits(tmp_path)
    splits = load_feature_splits(root_dir=tmp_path, include_unscaled=True)
    assert splits.unscaled_X_train is not None

    for key in ("dummy", "logistic_regression", "random_forest", "xgboost", "lightgbm"):
        X_tr = splits.X_train if key == "logistic_regression" else splits.unscaled_X_train
        X_va = splits.X_val if key == "logistic_regression" else splits.unscaled_X_val
        assert X_va is not None
        out = train_candidate_model(
            model_key=key,
            X_train=X_tr,
            y_train=splits.y_train,
            use_class_weight=True,
            random_seed=42,
            n_jobs=1,
            cv_splits=2,
            hpo_n_iter=2,
        )
        probs = out.estimator.predict_proba(X_va.to_numpy(dtype=np.float32))[:, 1]
        assert len(probs) == len(X_va)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_calibration_threshold_and_predictor_consistency(tmp_path: Path) -> None:
    """Verify calibration, cost threshold selection, SHA-256 verification, and single==batch."""
    _make_synthetic_splits(tmp_path)
    splits = load_feature_splits(root_dir=tmp_path, include_unscaled=True)
    assert splits.unscaled_X_train is not None and splits.unscaled_X_val is not None

    trained = train_candidate_model(
        model_key="random_forest",
        X_train=splits.unscaled_X_train,
        y_train=splits.y_train,
        use_class_weight=True,
        random_seed=42,
        n_jobs=1,
        cv_splits=2,
        hpo_n_iter=2,
    )
    cal_report, cal_models = evaluate_calibration_methods(
        trained.estimator,
        splits.unscaled_X_train.to_numpy(dtype=np.float32),
        splits.y_train,
        splits.unscaled_X_val.to_numpy(dtype=np.float32),
        splits.y_val,
        n_bins=5,
    )
    assert cal_report["best_method"] in {"uncalibrated", "sigmoid", "isotonic"}

    val_probs = cal_models[cal_report["best_method"]].predict_proba(
        splits.unscaled_X_val.to_numpy(dtype=np.float32)
    )[:, 1]
    thresh = optimize_decision_threshold(splits.y_val, val_probs, cost_fp=1.0, cost_fn=25.0)
    assert 0.0 < float(thresh["selected_threshold"]) < 1.0

    models_dir = tmp_path / "artifacts" / "models"
    save_model_artifact(
        model_id="selected_model_v1",
        estimator=cal_models[cal_report["best_method"]],
        models_dir=models_dir,
        metadata={
            "model_version": "v1",
            "requires_scaling": False,
            "feature_names_ordered": list(splits.unscaled_X_val.columns),
            "selected_threshold": float(thresh["selected_threshold"]),
        },
    )

    predictor = FraudModelPredictor.from_artifact_dir(
        models_dir / "selected_model_v1",
        verify_checksum=True,
    )
    batch_df = predictor.predict_batch(splits.unscaled_X_val.iloc[:5])
    single_res = predictor.predict_single(
        {k: float(v) for k, v in splits.unscaled_X_val.iloc[0].to_dict().items()}
    )
    assert float(batch_df.iloc[0]["fraud_probability"]) == pytest.approx(
        single_res.fraud_probability, abs=1e-6
    )

    # Schema mismatch & forbidden input rejection
    bad_df = splits.unscaled_X_val.iloc[:2].drop(columns=["transaction_amount"])
    with pytest.raises(FeatureSchemaError, match="Missing required features"):
        predictor.predict_batch(bad_df)

    leaked_df = splits.unscaled_X_val.iloc[:2].copy()
    leaked_df[next(iter(FORBIDDEN_INPUT_COLUMNS))] = 1.0
    with pytest.raises(FeatureSchemaError, match="Forbidden columns"):
        predictor.predict_batch(leaked_df)

    # Tampered model artifact checksum must fail
    (models_dir / "selected_model_v1" / "model.joblib").write_bytes(b"corrupted-model")
    with pytest.raises(ValueError, match="SHA-256 checksum"):
        FraudModelPredictor.from_artifact_dir(
            models_dir / "selected_model_v1", verify_checksum=True
        )


def test_test_labels_do_not_influence_selection_calibration_or_threshold(tmp_path: Path) -> None:
    """Inverting test labels must leave selection, calibration, and threshold identical."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    cfg_a = _make_synthetic_splits(dir_a, flip_test_labels=False)
    cfg_b = _make_synthetic_splits(dir_b, flip_test_labels=True)

    res_a = run_module4_training_pipeline(
        config_path=cfg_a,
        models_filter=["dummy", "logistic_regression", "lightgbm"],
        root_dir=dir_a,
    )
    res_b = run_module4_training_pipeline(
        config_path=cfg_b,
        models_filter=["dummy", "logistic_regression", "lightgbm"],
        root_dir=dir_b,
    )

    assert res_a["registry"]["selected_candidate_id"] == res_b["registry"]["selected_candidate_id"]
    assert res_a["calibration"]["best_method"] == res_b["calibration"]["best_method"]
    assert res_a["threshold"]["selected_threshold"] == res_b["threshold"]["selected_threshold"]
    assert (
        res_a["registry"]["selected_model"]["validation_metrics"]
        == res_b["registry"]["selected_model"]["validation_metrics"]
    )
    # Held-out test metrics SHOULD differ because test labels were inverted
    assert (
        res_a["registry"]["selected_model"]["test_metrics"]["pr_auc"]
        != res_b["registry"]["selected_model"]["test_metrics"]["pr_auc"]
    )
