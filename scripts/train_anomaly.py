"""CLI script to execute Module 5 unsupervised anomaly detection pipeline on PaySim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.anomaly.evaluation import run_module5_anomaly_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Train anomaly detectors, select threshold on validation, and evaluate test once."""
    parser = argparse.ArgumentParser(description="Train and evaluate Module 5 anomaly detectors.")
    parser.add_argument("--config", default="configs/anomaly.yaml", help="Path to anomaly.yaml")
    args = parser.parse_args(argv)

    result = run_module5_anomaly_pipeline(config_path=args.config)
    sel = result["registry"]["selected_detector"]
    overlap_test = result["supervised_vs_unsupervised"]["test"] or {}
    print(
        json.dumps(
            {
                "status": "ok",
                "profile": result["registry"]["profile"],
                "selected_candidate_id": result["registry"]["selected_candidate_id"],
                "selected_threshold": sel["selected_threshold"],
                "validation_pr_auc": sel["validation_metrics"]["pr_auc"],
                "test_pr_auc": sel["test_metrics"]["pr_auc"],
                "test_roc_auc": sel["test_metrics"]["roc_auc"],
                "test_recall": sel["test_metrics"]["recall"],
                "test_fpr": sel["test_metrics"]["fpr"],
                "test_detected_only_anomaly": overlap_test.get("detected_only_anomaly"),
                "test_additional_fp": overlap_test.get("additional_genuine_fp_from_anomaly"),
                "duration_seconds": result["evaluation"]["total_pipeline_duration_seconds"],
                "peak_traced_memory_mb": result["evaluation"]["peak_traced_memory_mb"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
