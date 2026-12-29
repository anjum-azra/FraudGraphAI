"""CLI harness to score one validation row or synthetic raw tx via AnomalyDetectorPredictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.anomaly.predictor import AnomalyDetectorPredictor  # noqa: E402
from ml.features.feature_pipeline import FeatureEngineeringPipeline, load_feature_config  # noqa: E402
from ml.features.preprocessing import FeaturePreprocessor  # noqa: E402
from ml.models.data_loader import load_feature_splits, load_model_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Score one validation feature row or one raw cold-start transaction."""
    parser = argparse.ArgumentParser(description="Score anomaly risk for a single transaction.")
    parser.add_argument("--config", default="configs/anomaly.yaml", help="Path to anomaly.yaml")
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/anomaly/selected_anomaly_v1",
        help="Path to frozen anomaly artifact directory",
    )
    parser.add_argument("--row-index", type=int, default=0, help="Validation row index")
    parser.add_argument(
        "--raw-sample",
        action="store_true",
        help="Score a synthetic cold-start TRANSFER via Module 3 FeatureEngineeringPipeline",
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
    predictor = AnomalyDetectorPredictor.from_artifact_dir(
        args.artifact_dir,
        preprocessing_path=prep_path,
        verify_checksum=True,
    )

    if args.raw_sample:
        feat_cfg = load_feature_config("configs/features.yaml")
        pipeline = FeatureEngineeringPipeline(
            windows=tuple(int(w) for w in feat_cfg["windows"]["rolling_hours"]),
            min_history_for_zscore=int(feat_cfg["behavioral"]["min_history_for_zscore"]),
            min_train_step=int(splits.meta_train["step"].min()),
        )
        pipeline.preprocessor = FeaturePreprocessor.load(prep_path)
        predictor.feature_pipeline = pipeline
        raw_tx = {
            "step": 13,
            "type": "TRANSFER",
            "amount": 550000.0,
            "nameOrig": "C_ANOM_SAMPLE_ORIG",
            "oldbalanceOrg": 550000.0,
            "nameDest": "C_ANOM_SAMPLE_DEST",
            "oldbalanceDest": 0.0,
        }
        res = predictor.predict_raw_transaction(raw_tx, pipeline.create_state(), commit_state=False)
        payload = {
            "mode": "raw_transaction_pipeline",
            "raw_anomaly_score": res.raw_anomaly_score,
            "normalized_anomaly_score": res.normalized_anomaly_score,
            "is_anomaly": res.is_anomaly,
            "threshold": res.threshold,
            "detector_name": res.detector_name,
            "behavioral_indicators": res.behavioral_indicators,
            "notice": res.notice,
        }
    else:
        src = (
            splits.X_val
            if predictor.requires_scaling or splits.unscaled_X_val is None
            else splits.unscaled_X_val
        )
        unscaled_src = splits.unscaled_X_val if splits.unscaled_X_val is not None else splits.X_val
        row_dict = {str(k): float(v) for k, v in src.iloc[args.row_index].to_dict().items()}
        ind_dict = {
            str(k): float(v) for k, v in unscaled_src.iloc[args.row_index].to_dict().items()
        }
        res = predictor.predict_single(row_dict, unscaled_indicators_row=ind_dict)
        payload = {
            "mode": "validation_feature_row",
            "row_index": args.row_index,
            "actual_label": int(splits.y_val[args.row_index]),
            "raw_anomaly_score": res.raw_anomaly_score,
            "normalized_anomaly_score": res.normalized_anomaly_score,
            "is_anomaly": res.is_anomaly,
            "threshold": res.threshold,
            "detector_name": res.detector_name,
            "behavioral_indicators": res.behavioral_indicators,
            "notice": res.notice,
        }

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
