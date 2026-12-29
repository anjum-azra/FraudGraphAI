"""CLI script to verify frozen selected_anomaly_v1 artifact without retraining."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from ml.anomaly.predictor import AnomalyDetectorPredictor  # noqa: E402
from ml.models.data_loader import load_feature_splits, load_model_config  # noqa: E402
from ml.models.metrics import compute_classification_metrics  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Verify validation and held-out test metrics from frozen selected_anomaly_v1."""
    parser = argparse.ArgumentParser(description="Verify frozen Module 5 anomaly artifact.")
    parser.add_argument("--config", default="configs/anomaly.yaml", help="Path to anomaly.yaml")
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/anomaly/selected_anomaly_v1",
        help="Path to frozen anomaly artifact directory",
    )
    args = parser.parse_args(argv)

    cfg = load_model_config(args.config)
    paths = cfg["paths"]
    splits = load_feature_splits(
        feature_manifest_path=paths["feature_manifest"],
        feature_registry_path=paths["feature_registry"],
        preprocessing_path=paths["preprocessing_pipeline"],
        include_unscaled=True,
    )
    predictor = AnomalyDetectorPredictor.from_artifact_dir(
        args.artifact_dir,
        preprocessing_path=paths["preprocessing_pipeline"],
        verify_checksum=True,
    )

    val_src = (
        splits.X_val
        if predictor.requires_scaling or splits.unscaled_X_val is None
        else splits.unscaled_X_val
    )
    test_src = (
        splits.X_test
        if predictor.requires_scaling or splits.unscaled_X_test is None
        else splits.unscaled_X_test
    )

    val_out = predictor.predict_batch(val_src)
    test_out = predictor.predict_batch(test_src)

    tau_01 = float(np.clip(predictor.threshold / 100.0, 0.0, 1.0))
    val_m = compute_classification_metrics(
        splits.y_val,
        np.clip(val_out["normalized_anomaly_score"].to_numpy() / 100.0, 0.0, 1.0),
        threshold=tau_01,
    )
    test_m = compute_classification_metrics(
        splits.y_test,
        np.clip(test_out["normalized_anomaly_score"].to_numpy() / 100.0, 0.0, 1.0),
        threshold=tau_01,
    )

    print(
        json.dumps(
            {
                "status": "verified",
                "detector_name": predictor.detector_name,
                "threshold": predictor.threshold,
                "validation_metrics": val_m,
                "test_metrics": test_m,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
