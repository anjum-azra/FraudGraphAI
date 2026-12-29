"""CLI harness to score a single validation/test row or raw transaction using Module 4 predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.features.feature_pipeline import FeatureEngineeringPipeline, load_feature_config  # noqa: E402
from ml.features.preprocessing import FeaturePreprocessor  # noqa: E402
from ml.models.data_loader import load_feature_splits, load_model_config  # noqa: E402
from ml.models.predictor import FraudModelPredictor  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Score one feature row by index or a sample raw transaction through causal features."""
    parser = argparse.ArgumentParser(
        description="Score a single transaction via FraudModelPredictor."
    )
    parser.add_argument("--config", default="configs/models.yaml", help="Path to models.yaml")
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/models/selected_model_v1",
        help="Path to frozen model artifact directory",
    )
    parser.add_argument("--row-index", type=int, default=0, help="Validation row index to score")
    parser.add_argument(
        "--raw-sample",
        action="store_true",
        help=(
            "Score a synthetic cold-start TRANSFER transaction via "
            "Module 3 FeatureEngineeringPipeline"
        ),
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
    prep_path = paths["preprocessing_pipeline"]
    predictor = FraudModelPredictor.from_artifact_dir(
        args.artifact_dir,
        preprocessing_path=prep_path,
        verify_checksum=True,
    )

    if args.raw_sample:
        feat_cfg = load_feature_config("configs/features.yaml")
        rolling_hours = tuple(int(w) for w in feat_cfg["windows"]["rolling_hours"])
        pipeline = FeatureEngineeringPipeline(
            windows=rolling_hours,
            min_history_for_zscore=int(feat_cfg["behavioral"]["min_history_for_zscore"]),
            min_train_step=int(splits.meta_train["step"].min()),
        )
        pipeline.preprocessor = FeaturePreprocessor.load(prep_path)
        predictor.feature_pipeline = pipeline
        raw_tx = {
            "step": 13,
            "type": "TRANSFER",
            "amount": 150000.0,
            "nameOrig": "C_SAMPLE_ORIG",
            "oldbalanceOrg": 150000.0,
            "nameDest": "C_SAMPLE_DEST",
            "oldbalanceDest": 0.0,
        }
        res = predictor.predict_raw_transaction(
            raw_tx,
            pipeline.create_state(),
            commit_state=False,
        )
        payload = {
            "mode": "raw_transaction_pipeline",
            "fraud_probability": res.fraud_probability,
            "predicted_label": res.predicted_label,
            "threshold": res.threshold,
            "model_id": res.model_id,
            "notice": res.notice,
        }
    else:
        src = (
            splits.X_val
            if predictor.requires_scaling or splits.unscaled_X_val is None
            else splits.unscaled_X_val
        )
        row_dict = {str(k): float(v) for k, v in src.iloc[args.row_index].to_dict().items()}
        res = predictor.predict_single(row_dict)
        payload = {
            "mode": "validation_feature_row",
            "row_index": args.row_index,
            "actual_label": int(splits.y_val[args.row_index]),
            "fraud_probability": res.fraud_probability,
            "predicted_label": res.predicted_label,
            "threshold": res.threshold,
            "model_id": res.model_id,
            "notice": res.notice,
        }

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
