"""Reusable internal anomaly inference service enforcing schema & training-fitted bounds."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.anomaly.detectors import BaseAnomalyDetector
from ml.anomaly.explainer import generate_behavioral_indicators
from ml.anomaly.normalizer import ScoreNormalizer
from ml.features.feature_pipeline import FeatureEngineeringPipeline
from ml.features.historical_state import HistoricalState
from ml.features.preprocessing import FeaturePreprocessor
from ml.models.data_loader import FORBIDDEN_INPUT_COLUMNS
from ml.models.predictor import FeatureSchemaError


@dataclass(frozen=True, slots=True)
class AnomalyPredictionResult:
    """Single-transaction anomaly risk result with normalized score and indicators."""

    raw_anomaly_score: float
    normalized_anomaly_score: float
    is_anomaly: int
    threshold: float
    detector_name: str
    detector_version: str
    behavioral_indicators: list[str]
    notice: str = (
        "Normalized anomaly score (0-100) measures statistical unusualness only, "
        "NOT probability or proof of fraud."
    )


class AnomalyDetectorPredictor:
    """Loads trusted anomaly detector + training ScoreNormalizer with SHA-256 verification."""

    def __init__(
        self,
        *,
        detector_wrapper: BaseAnomalyDetector,
        normalizer: ScoreNormalizer,
        metadata: dict[str, Any],
        preprocessor: FeaturePreprocessor | None = None,
        feature_pipeline: FeatureEngineeringPipeline | None = None,
    ) -> None:
        self.detector_wrapper = detector_wrapper
        self.normalizer = normalizer
        self.metadata = metadata
        self.detector_name = str(metadata["detector_id"])
        self.detector_version = str(metadata.get("detector_version", "v1"))
        self.feature_names = list(metadata["feature_names_ordered"])
        self.threshold = float(metadata["selected_threshold"])
        self.requires_scaling = bool(metadata.get("requires_scaling", False))
        self.preprocessor = preprocessor
        self.feature_pipeline = feature_pipeline

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: str | Path,
        *,
        preprocessing_path: str | Path | None = None,
        verify_checksum: bool = True,
    ) -> AnomalyDetectorPredictor:
        """Load bundle.joblib + metadata.json after verifying SHA-256 checksum."""
        adir = Path(artifact_dir)
        meta_path = adir / "metadata.json"
        bundle_path = adir / "detector.joblib"
        if not meta_path.exists() or not bundle_path.exists():
            raise FileNotFoundError(f"Missing detector.joblib or metadata.json in '{adir}'.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if verify_checksum and "artifact_sha256" in meta:
            actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
            if actual_sha != meta["artifact_sha256"]:
                raise ValueError("Anomaly artifact SHA-256 checksum verification failed.")

        bundle: dict[str, Any] = joblib.load(bundle_path)
        wrapper = BaseAnomalyDetector(
            detector_key=str(meta["detector_key"]),
            estimator=bundle["estimator"],
        )
        normalizer: ScoreNormalizer = bundle["normalizer"]
        prep = FeaturePreprocessor.load(preprocessing_path) if preprocessing_path else None
        return cls(
            detector_wrapper=wrapper,
            normalizer=normalizer,
            metadata=meta,
            preprocessor=prep,
        )

    def _validate_and_align(self, df: pd.DataFrame) -> np.ndarray:
        forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(df.columns)
        if forbidden:
            raise FeatureSchemaError(f"Forbidden columns present at inference: {sorted(forbidden)}")

        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise FeatureSchemaError(f"Missing required features: {missing[:10]}")

        aligned = np.asarray(df[self.feature_names].to_numpy(dtype=np.float32), dtype=np.float32)
        if not np.isfinite(aligned).all():
            raise FeatureSchemaError("Input feature matrix contains NaN or infinite values.")
        return aligned

    def predict_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Return raw score, normalized [0, 100] score, and thresholded anomaly flag."""
        if features_df.empty:
            return pd.DataFrame(
                columns=["raw_anomaly_score", "normalized_anomaly_score", "is_anomaly"]
            )
        X = self._validate_and_align(features_df)
        raw = self.detector_wrapper.score_raw(X)
        norm = self.normalizer.transform(raw)
        flags = (norm >= self.threshold).astype(np.int8)
        return pd.DataFrame(
            {
                "raw_anomaly_score": raw,
                "normalized_anomaly_score": norm,
                "is_anomaly": flags,
            },
            index=features_df.index,
        )

    def predict_single(
        self,
        feature_dict: dict[str, float],
        *,
        unscaled_indicators_row: dict[str, float] | None = None,
    ) -> AnomalyPredictionResult:
        """Score a single aligned feature dictionary and generate behavioral indicators."""
        df_one = pd.DataFrame([feature_dict])
        out = self.predict_batch(df_one)
        indicators = generate_behavioral_indicators(
            unscaled_indicators_row if unscaled_indicators_row is not None else feature_dict
        )
        return AnomalyPredictionResult(
            raw_anomaly_score=round(float(out.iloc[0]["raw_anomaly_score"]), 6),
            normalized_anomaly_score=round(float(out.iloc[0]["normalized_anomaly_score"]), 4),
            is_anomaly=int(out.iloc[0]["is_anomaly"]),
            threshold=self.threshold,
            detector_name=self.detector_name,
            detector_version=self.detector_version,
            behavioral_indicators=indicators,
        )

    def predict_raw_transaction(
        self,
        raw_tx: dict[str, Any],
        state: HistoricalState,
        *,
        commit_state: bool = False,
    ) -> AnomalyPredictionResult:
        """Compute causal Module 3 features and score raw transaction safely."""
        if self.feature_pipeline is None or self.preprocessor is None:
            raise RuntimeError(
                "predict_raw_transaction requires both feature_pipeline and preprocessor."
            )
        self.feature_pipeline.preprocessor = self.preprocessor
        # Compute unscaled values for human-readable behavioral indicators
        raw_feats = self.feature_pipeline.transform_single_transaction(
            raw_tx,
            state,
            apply_preprocessor=True,
            apply_scaling=False,
            commit_state=False,
        )
        if self.requires_scaling:
            model_feats = self.feature_pipeline.transform_single_transaction(
                raw_tx,
                state,
                apply_preprocessor=True,
                apply_scaling=True,
                commit_state=commit_state,
            )
        else:
            model_feats = raw_feats
            if commit_state:
                state.commit_transaction(
                    step=int(raw_tx["step"]),
                    tx_type=str(raw_tx["type"]),
                    amount=float(raw_tx["amount"]),
                    orig=str(raw_tx["nameOrig"]),
                    dest=str(raw_tx["nameDest"]),
                )
        return self.predict_single(model_feats, unscaled_indicators_row=raw_feats)
