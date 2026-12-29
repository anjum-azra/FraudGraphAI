"""CLI script to train and evaluate Module 4 supervised fraud detection models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.models.evaluation import run_module4_training_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Train candidate models, run ablations/calibration/thresholding, and evaluate test."""
    parser = argparse.ArgumentParser(description="Train and evaluate Module 4 fraud models.")
    parser.add_argument("--config", default="configs/models.yaml", help="Path to models.yaml")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help=(
            "Optional subset of model IDs "
            "(dummy logistic_regression random_forest xgboost lightgbm)"
        ),
    )
    args = parser.parse_args(argv)

    result = run_module4_training_pipeline(
        config_path=args.config,
        models_filter=args.models,
    )
    sel = result["registry"]["selected_model"]
    print(
        json.dumps(
            {
                "status": "ok",
                "profile": result["registry"]["profile"],
                "selected_candidate_id": result["registry"]["selected_candidate_id"],
                "calibration_method": sel["calibration_method"],
                "selected_threshold": sel["selected_threshold"],
                "validation_pr_auc": sel["validation_metrics"]["pr_auc"],
                "test_pr_auc": sel["test_metrics"]["pr_auc"],
                "test_roc_auc": sel["test_metrics"]["roc_auc"],
                "test_f1": sel["test_metrics"]["f1_score"],
                "duration_seconds": result["benchmarks"]["total_pipeline_duration_seconds"],
                "peak_traced_memory_mb": result["benchmarks"]["peak_traced_memory_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
