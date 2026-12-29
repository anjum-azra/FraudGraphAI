"""Scikit-learn preprocessing pipeline fitted exclusively on training data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data.schema import PAYSIM_TRANSACTION_TYPES


@dataclass
class FeaturePreprocessor:
    """Fits OHE, median imputer, and optional scaler on Training data only."""

    numeric_columns: list[str]
    scale_numeric: bool = True
    encoder: OneHotEncoder | None = None
    imputer: SimpleImputer | None = None
    scaler: StandardScaler | None = None
    feature_names_out: list[str] | None = None

    def fit(
        self, train_features_df: pd.DataFrame, train_raw_types: pd.Series
    ) -> FeaturePreprocessor:
        """Fit categorical encoder, numeric imputer, and scaler strictly on training split."""
        self.encoder = OneHotEncoder(
            categories=[list(PAYSIM_TRANSACTION_TYPES)],
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
        self.encoder.fit(train_raw_types.astype("string").fillna("UNKNOWN").to_frame(name="type"))

        non_ohe_cols = [c for c in self.numeric_columns if not c.startswith("type_")]
        self.imputer = SimpleImputer(strategy="median")
        imputed = self.imputer.fit_transform(
            train_features_df[non_ohe_cols].to_numpy(dtype=np.float64)
        )

        if self.scale_numeric:
            self.scaler = StandardScaler()
            self.scaler.fit(imputed)

        ohe_names = [f"type_{cat}" for cat in PAYSIM_TRANSACTION_TYPES]
        self.feature_names_out = non_ohe_cols + ohe_names
        return self

    def transform(
        self,
        features_df: pd.DataFrame,
        raw_types: pd.Series,
        *,
        apply_scaling: bool | None = None,
    ) -> pd.DataFrame:
        """Transform features using training-fitted encoder, imputer, and optional scaler."""
        if self.encoder is None or self.imputer is None or self.feature_names_out is None:
            raise RuntimeError("FeaturePreprocessor must be fitted before calling transform().")

        use_scale = self.scale_numeric if apply_scaling is None else apply_scaling
        non_ohe_cols = [c for c in self.numeric_columns if not c.startswith("type_")]

        # Replace any +/-inf safely with NaN before median imputation
        num_arr = features_df[non_ohe_cols].to_numpy(dtype=np.float64, copy=True)
        num_arr[~np.isfinite(num_arr)] = np.nan
        num_imputed = self.imputer.transform(num_arr)

        if use_scale:
            if self.scaler is None:
                raise RuntimeError(
                    "Scaler requested but preprocessor was fitted with scale_numeric=False."
                )
            num_out = self.scaler.transform(num_imputed)
        else:
            num_out = num_imputed

        ohe_out = self.encoder.transform(
            raw_types.astype("string").fillna("UNKNOWN").to_frame(name="type")
        )
        combined = np.hstack([num_out, ohe_out])
        return pd.DataFrame(combined, columns=self.feature_names_out, index=features_df.index)

    def save_artifacts(self, output_dir: str | Path) -> dict[str, str]:
        """Serialize fitted encoder, imputer+scaler, and complete preprocessor via joblib."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        encoder_path = out / "encoder.joblib"
        scaler_path = out / "scaler.joblib"
        pipeline_path = out / "preprocessing_pipeline.joblib"

        joblib.dump(self.encoder, encoder_path)
        scaler_bundle = Pipeline(steps=[("imputer", self.imputer), ("scaler", self.scaler)])
        joblib.dump(scaler_bundle, scaler_path)
        joblib.dump(self, pipeline_path)
        return {
            "encoder": str(encoder_path),
            "scaler": str(scaler_path),
            "preprocessing_pipeline": str(pipeline_path),
        }

    @classmethod
    def load(cls, pipeline_path: str | Path) -> FeaturePreprocessor:
        """Load trusted project preprocessing pipeline artifact."""
        loaded: Any = joblib.load(Path(pipeline_path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FeaturePreprocessor, got {type(loaded).__name__}")
        return loaded
