"""Automated unit, anti-leakage, and integration tests for Module 5 anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml.anomaly.detectors import (
    BaseAnomalyDetector,
    IsolationForestDetector,
    LocalOutlierFactorDetector,
    StatisticalAnomalyDetector,
    StatisticalAnomalyModel,
)
from ml.anomaly.evaluation import run_module5_anomaly_pipeline
from ml.anomaly.explainer import generate_behavioral_indicators
from ml.anomaly.normalizer import ScoreNormalizer
from ml.anomaly.predictor import AnomalyDetectorPredictor
from ml.anomaly.thresholding import analyze_anomaly_thresholds
from ml.features.preprocessing import FeaturePreprocessor
from ml.models.data_loader import FORBIDDEN_INPUT_COLUMNS
from ml.models.predictor import FeatureSchemaError


def _make_anomaly_workspace(tmp_path: Path, *, flip_test_labels: bool = False) -> Path:
    """Create a deterministic mini chronological parquet workspace for Module 5 tests."""
    rng = np.random.default_rng(7)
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
        "origin_transaction_amount_zscore",
        "origin_tx_count_last_1h",
        "constant_zero_feature",
    ]

    def _build_split(n: int, step_start: int, step_end: int, invert: bool = False):
        steps = np.linspace(step_start, step_end, n, dtype=np.int32)
        amt = rng.normal(loc=100.0, scale=20.0, size=n)
        bal = rng.normal(loc=500.0, scale=40.0, size=n)
        hist = rng.integers(1, 10, size=n).astype(float)
        z = rng.normal(loc=0.0, scale=0.8, size=n)
        v1h = rng.integers(0, 2, size=n).astype(float)
        # Inject clear statistical anomalies on the first 5 rows
        amt[:5] = 900.0
        z[:5] = 6.5
        v1h[:5] = 8.0
        y = np.zeros(n, dtype=np.int8)
        y[:5] = 1
        if invert:
            y = 1 - y
        df_feat = pd.DataFrame(
            {
                "transaction_amount": amt,
                "origin_balance_before": bal,
                "simulated_step": steps.astype(float),
                "origin_previous_transaction_count": hist,
                "origin_transaction_amount_zscore": z,
                "origin_tx_count_last_1h": v1h,
                "constant_zero_feature": np.zeros(n, dtype=float),
            }
        )
        df_meta = pd.DataFrame({"step": steps, "isFraud": y, "tx_id": np.arange(n)})
        return df_feat, df_meta

    X_tr_raw, m_tr = _build_split(120, 1, 6)
    X_va_raw, m_va = _build_split(80, 7, 9)
    X_te_raw, m_te = _build_split(80, 10, 12, invert=flip_test_labels)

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
        "dataset_version": "anomaly-fixture-v1",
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
            "supervised_model_dir": "artifacts/models/selected_model_v1",
            "anomaly_dir": "artifacts/anomaly",
            "reports_dir": "reports/anomaly",
            "figures_dir": "reports/anomaly/figures",
        },
        "feature_groups": {
            "primary_group": "D_relationship_enhanced",
            "comparison_groups": ["A_transaction_baseline", "D_relationship_enhanced"],
        },
        "detectors": {
            "isolation_forest": {
                "n_estimators": 25,
                "max_samples": 64,
                "contamination": "auto",
                "n_jobs": 1,
            },
            "local_outlier_factor": {
                "n_neighbors": 10,
                "max_train_rows": 80,
                "contamination": "auto",
                "n_jobs": 1,
            },
            "statistical_baseline": {"clip_z": 10.0, "iqr_scale": 1.5},
        },
        "thresholding": {
            "training_percentiles": [95.0, 99.0],
            "max_alert_rate_pct": 10.0,
            "cost_fp": 1.0,
            "cost_fn": 25.0,
            "selection_strategy": "validation_cost_within_budget",
        },
    }
    cfg_path = cdir / "anomaly.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_statistical_zero_variance_normalizer_and_score_direction() -> None:
    """Verify zero-variance handling, score direction, and [0, 100] normalization."""
    df_train = pd.DataFrame(
        {
            "transaction_amount": [10.0, 12.0, 11.0, 10.5, 11.5],
            "constant_col": [5.0, 5.0, 5.0, 5.0, 5.0],
            "origin_transaction_amount_zscore": [0.1, -0.2, 0.0, 0.2, -0.1],
        }
    )
    stat_out = StatisticalAnomalyDetector(X_train=df_train)
    assert isinstance(stat_out.estimator, StatisticalAnomalyModel)
    wrapper = BaseAnomalyDetector(detector_key="statistical_baseline", estimator=stat_out.estimator)

    raw_train = wrapper.score_raw(df_train.to_numpy(dtype=np.float32))
    norm = ScoreNormalizer().fit(raw_train)

    extreme = pd.DataFrame(
        {
            "transaction_amount": [9999.0, 11.0, np.nan],
            "constant_col": [5.0, 5.0, 5.0],
            "origin_transaction_amount_zscore": [12.0, 0.0, np.inf],
        }
    )
    raw_test = wrapper.score_raw(extreme.to_numpy(dtype=np.float32))
    assert raw_test[0] > raw_test[1]
    normed = norm.transform(raw_test)
    assert np.all(np.isfinite(normed))
    assert np.all((normed >= 0.0) & (normed <= 100.0))
    assert normed[0] >= normed[1]


def test_unsupervised_detectors_train_without_labels_and_extract_indicators(tmp_path: Path) -> None:
    """IF, LOF(novelty=True), and Statistical fit cleanly without labels + give evidence."""
    _make_anomaly_workspace(tmp_path)
    from ml.models.data_loader import load_feature_splits

    splits = load_feature_splits(root_dir=tmp_path, include_unscaled=True)
    assert splits.unscaled_X_train is not None and splits.unscaled_X_val is not None

    if_out = IsolationForestDetector(
        X_train=splits.unscaled_X_train, n_estimators=20, max_samples=64, n_jobs=1
    )
    lof_out = LocalOutlierFactorDetector(
        X_train_scaled=splits.X_train, n_neighbors=10, max_train_rows=80, n_jobs=1
    )
    stat_out = StatisticalAnomalyDetector(X_train=splits.unscaled_X_train)

    for det_out, df_va in (
        (if_out, splits.unscaled_X_val),
        (lof_out, splits.X_val),
        (stat_out, splits.unscaled_X_val),
    ):
        w = BaseAnomalyDetector(detector_key=det_out.detector_key, estimator=det_out.estimator)
        scores = w.score_raw(df_va.to_numpy(dtype=np.float32))
        assert len(scores) == len(df_va)
        assert np.all(np.isfinite(scores))
        # Injected anomalous first 5 rows should score above normal median on average
        assert float(np.mean(scores[:5])) > float(np.median(scores[5:]))

    inds = generate_behavioral_indicators(
        {
            "transaction_amount": 500000.0,
            "origin_transaction_amount_zscore": 5.2,
            "origin_tx_count_last_1h": 6.0,
            "first_time_counterparty_indicator": 1.0,
            "origin_cold_start_flag": 0.0,
        }
    )
    assert len(inds) >= 3
    assert any("standard deviations" in i for i in inds)


def test_threshold_selection_respects_budget_and_test_isolation(tmp_path: Path) -> None:
    """Inverting held-out test labels must never alter selected detector or threshold."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    cfg_a = _make_anomaly_workspace(dir_a, flip_test_labels=False)
    cfg_b = _make_anomaly_workspace(dir_b, flip_test_labels=True)

    res_a = run_module5_anomaly_pipeline(config_path=cfg_a, root_dir=dir_a)
    res_b = run_module5_anomaly_pipeline(config_path=cfg_b, root_dir=dir_b)

    assert res_a["registry"]["selected_candidate_id"] == res_b["registry"]["selected_candidate_id"]
    assert res_a["threshold"]["selected_threshold"] == res_b["threshold"]["selected_threshold"]
    assert (
        res_a["registry"]["selected_detector"]["validation_metrics"]
        == res_b["registry"]["selected_detector"]["validation_metrics"]
    )
    assert (
        res_a["registry"]["selected_detector"]["test_metrics"]["pr_auc"]
        != res_b["registry"]["selected_detector"]["test_metrics"]["pr_auc"]
    )

    thresh_info = analyze_anomaly_thresholds(
        train_norm_scores=np.linspace(0, 99, 100),
        val_norm_scores=np.concatenate([np.full(95, 10.0), np.full(5, 98.0)]),
        y_val=np.concatenate([np.zeros(95, dtype=np.int8), np.ones(5, dtype=np.int8)]),
        max_alert_rate_pct=10.0,
    )
    assert 0.0 <= thresh_info["selected_threshold"] <= 100.0


def test_predictor_parity_schema_checksum_and_forbidden_columns(tmp_path: Path) -> None:
    """Verify SHA-256 verification, schema guard, forbidden rejection, and batch==single."""
    cfg_path = _make_anomaly_workspace(tmp_path)
    run_module5_anomaly_pipeline(config_path=cfg_path, root_dir=tmp_path)

    from ml.models.data_loader import load_feature_splits

    splits = load_feature_splits(root_dir=tmp_path, include_unscaled=True)
    pred = AnomalyDetectorPredictor.from_artifact_dir(
        tmp_path / "artifacts" / "anomaly" / "selected_anomaly_v1",
        verify_checksum=True,
    )
    src = (
        splits.X_val
        if pred.requires_scaling or splits.unscaled_X_val is None
        else splits.unscaled_X_val
    )
    batch = pred.predict_batch(src.iloc[:4])
    single = pred.predict_single({k: float(v) for k, v in src.iloc[0].to_dict().items()})
    assert float(batch.iloc[0]["normalized_anomaly_score"]) == pytest.approx(
        single.normalized_anomaly_score, abs=1e-3
    )

    with pytest.raises(FeatureSchemaError, match="Missing required features"):
        pred.predict_batch(src.iloc[:2].drop(columns=["transaction_amount"]))

    leaked = src.iloc[:2].copy()
    leaked[next(iter(FORBIDDEN_INPUT_COLUMNS))] = 1.0
    with pytest.raises(FeatureSchemaError, match="Forbidden columns"):
        pred.predict_batch(leaked)

    (tmp_path / "artifacts" / "anomaly" / "selected_anomaly_v1" / "detector.joblib").write_bytes(
        b"tampered"
    )
    with pytest.raises(ValueError, match="SHA-256 checksum"):
        AnomalyDetectorPredictor.from_artifact_dir(
            tmp_path / "artifacts" / "anomaly" / "selected_anomaly_v1",
            verify_checksum=True,
        )
