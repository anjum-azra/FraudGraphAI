"""Unsupervised anomaly detection estimators (Isolation Forest, LOF, Statistical Baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


class StatisticalAnomalyModel(BaseEstimator):
    """Interpretable statistical anomaly baseline combining Z, MAD, IQR, and behavior/velocity."""

    def __init__(
        self,
        *,
        feature_names: list[str],
        clip_z: float = 10.0,
        iqr_scale: float = 1.5,
    ) -> None:
        self.feature_names = list(feature_names)
        self.clip_z = float(clip_z)
        self.iqr_scale = float(iqr_scale)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> StatisticalAnomalyModel:
        """Fit per-feature mean, std, median, MAD, and IQR bounds strictly without labels."""
        del y  # Strictly unsupervised: labels are never inspected
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)

        self.means_ = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0)
        self.valid_std_mask_ = stds > 1e-9
        self.stds_ = np.where(self.valid_std_mask_, stds, 1.0)

        self.medians_ = np.median(arr, axis=0)
        abs_dev = np.abs(arr - self.medians_)
        raw_mad = np.median(abs_dev, axis=0) * 1.4826
        self.valid_mad_mask_ = raw_mad > 1e-9
        self.mads_ = np.where(self.valid_mad_mask_, raw_mad, 1.0)

        self.q1_ = np.quantile(arr, 0.25, axis=0)
        self.q3_ = np.quantile(arr, 0.75, axis=0)
        iqr = self.q3_ - self.q1_
        self.valid_iqr_mask_ = iqr > 1e-9
        self.iqr_ = np.where(self.valid_iqr_mask_, iqr, 1.0)

        behavior_candidates = {
            "origin_transaction_amount_zscore",
            "origin_amount_to_historical_mean_ratio",
            "origin_tx_count_last_1h",
            "origin_short_to_long_activity_ratio",
            "destination_transaction_amount_zscore",
            "destination_activity_deviation",
        }
        self.behavior_indices_ = [
            idx for idx, name in enumerate(self.feature_names) if name in behavior_candidates
        ]
        return self

    def raw_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute non-negative composite anomaly scores (higher = more anomalous)."""
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, self.means_)

        # 1. Standard Z-score on non-constant features
        z_raw = np.abs(arr - self.means_) / self.stds_
        z_masked = np.where(self.valid_std_mask_, np.clip(z_raw, 0.0, self.clip_z), 0.0)
        z_component = np.mean(z_masked, axis=1)

        # 2. Modified Z-score via Median Absolute Deviation (MAD)
        mad_raw = np.abs(arr - self.medians_) / self.mads_
        mad_masked = np.where(self.valid_mad_mask_, np.clip(mad_raw, 0.0, self.clip_z), 0.0)
        mad_component = np.mean(mad_masked, axis=1)

        # 3. IQR fence exceedance
        upper = np.maximum(0.0, arr - (self.q3_ + self.iqr_scale * self.iqr_))
        lower = np.maximum(0.0, (self.q1_ - self.iqr_scale * self.iqr_) - arr)
        iqr_raw = (upper + lower) / self.iqr_
        iqr_masked = np.where(self.valid_iqr_mask_, np.clip(iqr_raw, 0.0, self.clip_z), 0.0)
        iqr_component = np.mean(iqr_masked, axis=1)

        # 4. Behavioral & velocity deviation magnitude
        if self.behavior_indices_:
            beh_vals = np.clip(np.abs(arr[:, self.behavior_indices_]), 0.0, self.clip_z)
            beh_component = np.mean(beh_vals, axis=1)
        else:
            beh_component = np.zeros(len(arr), dtype=np.float64)

        return (
            0.25 * z_component + 0.30 * mad_component + 0.25 * iqr_component + 0.20 * beh_component
        )

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Sklearn convention: negative raw anomaly score so lower = more anomalous."""
        return -self.raw_anomaly_scores(X)


@dataclass(frozen=True, slots=True)
class TrainedDetectorOutput:
    """Result container from fitting an unsupervised anomaly detector."""

    detector_id: str
    detector_key: str
    display_name: str
    requires_scaling: bool
    estimator: Any
    hyperparameters: dict[str, Any]
    training_duration_seconds: float
    train_rows_used: int
    label_assisted_novelty: bool = False


class BaseAnomalyDetector:
    """Wrapper unifying raw score extraction so higher ALWAYS = more anomalous."""

    def __init__(self, *, detector_key: str, estimator: Any) -> None:
        self.detector_key = detector_key
        self.estimator = estimator

    def score_raw(self, X: np.ndarray) -> np.ndarray:
        """Return continuous raw anomaly scores where larger values mean greater abnormality."""
        arr = np.asarray(X, dtype=np.float32)
        if isinstance(self.estimator, StatisticalAnomalyModel):
            return self.estimator.raw_anomaly_scores(arr)
        # IsolationForest and LOF(novelty=True) return positive values for inliers, negative for outliers
        return -np.asarray(self.estimator.decision_function(arr), dtype=np.float64)


def IsolationForestDetector(
    *,
    X_train: pd.DataFrame,
    n_estimators: int = 100,
    max_samples: int | float = 2048,
    contamination: str | float = "auto",
    random_seed: int = 42,
    n_jobs: int = 2,
    label_assisted_novelty: bool = False,
) -> TrainedDetectorOutput:
    """Train Isolation Forest on training features without labels."""
    t0 = time.perf_counter()
    eff_samples: int | float = (
        min(int(max_samples), len(X_train)) if isinstance(max_samples, int) else max_samples
    )
    est = IsolationForest(
        n_estimators=n_estimators,
        max_samples=eff_samples,
        contamination=contamination,
        random_state=random_seed,
        n_jobs=n_jobs,
    )
    est.fit(X_train.to_numpy(dtype=np.float32))
    elapsed = round(time.perf_counter() - t0, 3)

    det_id = (
        "isolation_forest_genuine_novelty_v1" if label_assisted_novelty else "isolation_forest_v1"
    )
    disp = (
        "Isolation Forest (Label-Assisted Genuine Only)"
        if label_assisted_novelty
        else "Isolation Forest (Unsupervised)"
    )
    return TrainedDetectorOutput(
        detector_id=det_id,
        detector_key="isolation_forest",
        display_name=disp,
        requires_scaling=False,
        estimator=est,
        hyperparameters={
            "n_estimators": n_estimators,
            "max_samples": eff_samples,
            "contamination": contamination,
        },
        training_duration_seconds=elapsed,
        train_rows_used=int(len(X_train)),
        label_assisted_novelty=label_assisted_novelty,
    )


def LocalOutlierFactorDetector(
    *,
    X_train_scaled: pd.DataFrame,
    n_neighbors: int = 25,
    max_train_rows: int = 15000,
    contamination: str | float = "auto",
    random_seed: int = 42,
    n_jobs: int = 2,
) -> TrainedDetectorOutput:
    """Train Local Outlier Factor (novelty=True) on bounded deterministic scaled sample."""
    t0 = time.perf_counter()
    arr = X_train_scaled.to_numpy(dtype=np.float32)
    if len(arr) > max_train_rows:
        rng = np.random.default_rng(random_seed)
        idx = np.sort(rng.choice(len(arr), size=max_train_rows, replace=False))
        fit_arr = arr[idx]
    else:
        fit_arr = arr

    eff_neighbors = min(n_neighbors, max(2, len(fit_arr) - 1))
    est = LocalOutlierFactor(
        n_neighbors=eff_neighbors,
        contamination=contamination,
        novelty=True,
        n_jobs=n_jobs,
    )
    est.fit(fit_arr)
    elapsed = round(time.perf_counter() - t0, 3)
    return TrainedDetectorOutput(
        detector_id="local_outlier_factor_v1",
        detector_key="local_outlier_factor",
        display_name="Local Outlier Factor (novelty=True)",
        requires_scaling=True,
        estimator=est,
        hyperparameters={
            "n_neighbors": eff_neighbors,
            "max_train_rows": int(len(fit_arr)),
            "novelty": True,
        },
        training_duration_seconds=elapsed,
        train_rows_used=int(len(fit_arr)),
    )


def StatisticalAnomalyDetector(
    *,
    X_train: pd.DataFrame,
    clip_z: float = 10.0,
    iqr_scale: float = 1.5,
) -> TrainedDetectorOutput:
    """Fit interpretable Statistical Baseline (Z, MAD, IQR, behavioral/velocity deviations)."""
    t0 = time.perf_counter()
    est = StatisticalAnomalyModel(
        feature_names=list(X_train.columns),
        clip_z=clip_z,
        iqr_scale=iqr_scale,
    )
    est.fit(X_train.to_numpy(dtype=np.float64))
    elapsed = round(time.perf_counter() - t0, 3)
    return TrainedDetectorOutput(
        detector_id="statistical_baseline_v1",
        detector_key="statistical_baseline",
        display_name="Statistical Baseline (Z + MAD + IQR + Velocity)",
        requires_scaling=False,
        estimator=est,
        hyperparameters={"clip_z": clip_z, "iqr_scale": iqr_scale},
        training_duration_seconds=elapsed,
        train_rows_used=int(len(X_train)),
    )
