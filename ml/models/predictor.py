"""Reusable internal prediction service enforcing feature schema and causal preprocessing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ml.features.feature_pipeline import FeatureEngineeringPipeline
from ml.features.historical_state import HistoricalState
from ml.features.preprocessing import FeaturePreprocessor
from ml.models.data_loader import FORBIDDEN_INPUT_COLUMNS


class FeatureSchemaError(ValueError):
    """Raised when inference inputs violate required feature schema or contain NaN/Inf."""


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Single-transaction fraud risk probability and thresholded label."""

    fraud_probability: float
    predicted_label: int
    threshold: float
    model_id: str
    model_version: str
    notice: str = "Risk probability indicator for investigative triage only; not proof of fraud."


class FraudModelPredictor:
    """Loads a trusted serialized model artifact and enforces consistent feature order."""

    def __init__(
        self,
        *,
        estimator: BaseEstimator,
        metadata: dict[str, Any],
        preprocessor: FeaturePreprocessor | None = None,
        feature_pipeline: FeatureEngineeringPipeline | None = None,
    ) -> None:
        self.estimator = estimator
        self.metadata = metadata
        self.model_id = str(metadata["model_id"])
        self.model_version = str(metadata.get("model_version", "v1"))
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
    ) -> FraudModelPredictor:
        """Load model.joblib + metadata.json after verifying SHA-256 integrity."""
        import json

        adir = Path(artifact_dir)
        meta_path = adir / "metadata.json"
        model_path = adir / "model.joblib"
        if not meta_path.exists() or not model_path.exists():
            raise FileNotFoundError(f"Missing model.joblib or metadata.json in '{adir}'.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if verify_checksum and "artifact_sha256" in meta:
            actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual_sha != meta["artifact_sha256"]:
                raise ValueError("Model artifact SHA-256 checksum verification failed.")

        est: BaseEstimator = joblib.load(model_path)
        prep = FeaturePreprocessor.load(preprocessing_path) if preprocessing_path else None
        return cls(estimator=est, metadata=meta, preprocessor=prep)

    def _validate_and_align(self, df: pd.DataFrame) -> np.ndarray:
        forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(df.columns)
        if forbidden:
            raise FeatureSchemaError(f"Forbidden columns present at inference: {sorted(forbidden)}")

        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise FeatureSchemaError(f"Missing required features: {missing[:10]}")

        aligned: np.ndarray = np.asarray(
            df[self.feature_names].to_numpy(dtype=np.float32), dtype=np.float32
        )
        if not np.isfinite(aligned).all():
            raise FeatureSchemaError("Input feature matrix contains NaN or infinite values.")
        return aligned

    def predict_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Return fraud probabilities and binary classifications for a feature DataFrame."""
        if features_df.empty:
            return pd.DataFrame(columns=["fraud_probability", "predicted_label"])
        X = self._validate_and_align(features_df)
        probs = np.clip(self.estimator.predict_proba(X)[:, 1], 0.0, 1.0)
        labels = (probs >= self.threshold).astype(np.int8)
        return pd.DataFrame(
            {
                "fraud_probability": probs,
                "predicted_label": labels,
            },
            index=features_df.index,
        )

    def predict_single(self, feature_dict: dict[str, float]) -> PredictionResult:
        """Score a single pre-computed feature dictionary."""
        df_one = pd.DataFrame([feature_dict])
        out = self.predict_batch(df_one)
        prob = float(out.iloc[0]["fraud_probability"])
        lbl = int(out.iloc[0]["predicted_label"])
        return PredictionResult(
            fraud_probability=prob,
            predicted_label=lbl,
            threshold=self.threshold,
            model_id=self.model_id,
            model_version=self.model_version,
        )

    def predict_raw_transaction(
        self,
        raw_tx: dict[str, Any],
        state: HistoricalState,
        *,
        commit_state: bool = False,
    ) -> PredictionResult:
        """Compute point-in-time features via Module 3 pipeline + preprocessor, then score."""
        if self.feature_pipeline is None or self.preprocessor is None:
            raise RuntimeError(
                "predict_raw_transaction requires both feature_pipeline and preprocessor."
            )
        self.feature_pipeline.preprocessor = self.preprocessor
        feat_dict = self.feature_pipeline.transform_single_transaction(
            raw_tx,
            state,
            apply_preprocessor=True,
            apply_scaling=self.requires_scaling,
            commit_state=commit_state,
        )
        return self.predict_single(feat_dict)
