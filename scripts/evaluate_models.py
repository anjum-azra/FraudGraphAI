"""CLI script to verify serialized Module 4 model evaluation metrics without retraining."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.models.data_loader import load_feature_splits, load_model_config  # noqa: E402
from ml.models.metrics import compute_classification_metrics  # noqa: E402
from ml.models.predictor import FraudModelPredictor  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Load frozen selected_model_v1 artifact and verify held-out validation/test metrics."""
    parser = argparse.ArgumentParser(description="Verify frozen Module 4 model artifact metrics.")
    parser.add_argument("--config", default="configs/models.yaml", help="Path to models.yaml")
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/models/selected_model_v1",
        help="Path to frozen model artifact directory",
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
    predictor = FraudModelPredictor.from_artifact_dir(
        args.artifact_dir,
        preprocessing_path=paths["preprocessing_pipeline"],
        verify_checksum=True,
    )

    val_source = (
        splits.X_val
        if predictor.requires_scaling or splits.unscaled_X_val is None
        else splits.unscaled_X_val
    )
    test_source = (
        splits.X_test
        if predictor.requires_scaling or splits.unscaled_X_test is None
        else splits.unscaled_X_test
    )

    val_preds = predictor.predict_batch(val_source)
    test_preds = predictor.predict_batch(test_source)

    val_metrics = compute_classification_metrics(
        splits.y_val,
        val_preds["fraud_probability"].to_numpy(),
        threshold=predictor.threshold,
    )
    test_metrics = compute_classification_metrics(
        splits.y_test,
        test_preds["fraud_probability"].to_numpy(),
        threshold=predictor.threshold,
    )

    print(
        json.dumps(
            {
                "status": "verified",
                "model_id": predictor.model_id,
                "threshold": predictor.threshold,
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
