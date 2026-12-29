"""Tests for Module 4 read-only ML model analytics endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _auth_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_model_endpoints_require_auth_and_handle_missing_artifacts(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Unauthenticated calls return 401; missing model artifacts return trained=False / 404."""
    assert client.get("/api/v1/models/status").status_code == 401

    headers = _auth_headers(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    status_res = client.get("/api/v1/models/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["trained"] is False

    metrics_res = client.get("/api/v1/models/metrics", headers=headers)
    assert metrics_res.status_code == 404
    assert metrics_res.json()["error"]["code"] == "MODEL_ARTIFACT_NOT_FOUND"


def test_model_endpoints_serve_generated_artifacts(
    tmp_path: Path,
    migrated_db: str,
    test_settings: Settings,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """All 8 /api/v1/models/* endpoints serve validated Module 4 artifacts cleanly."""
    root = tmp_path / "models_root"
    mdir = root / "artifacts" / "models"
    sel_dir = mdir / "selected_model_v1"
    rdir = root / "reports" / "models"
    sel_dir.mkdir(parents=True)
    rdir.mkdir(parents=True)

    (sel_dir / "model.joblib").write_bytes(b"JOBLIB")

    sample_metrics = {
        "threshold": 0.42,
        "pr_auc": 0.85,
        "pr_auc_definition": "sklearn.metrics.average_precision_score",
        "roc_auc": 0.96,
        "precision": 0.8,
        "recall": 0.85,
        "f1_score": 0.824,
        "accuracy": 0.999,
        "balanced_accuracy": 0.925,
        "fpr": 0.0004,
        "fnr": 0.15,
        "brier_score": 0.0012,
        "expected_cost_loss": 52.0,
        "cost_fp": 1.0,
        "cost_fn": 25.0,
        "predicted_alerts": 15,
        "missed_fraud": 2,
        "confusion_matrix": {"tp": 12, "fp": 3, "tn": 37498, "fn": 2},
    }
    sample_bench = {
        "batch_rows": 41485,
        "batch_duration_ms": 48.2,
        "batch_throughput_tx_per_sec": 860684.6,
        "single_samples": 200,
        "latency_p50_ms": 0.45,
        "latency_p95_ms": 0.82,
        "latency_p99_ms": 1.12,
    }
    selected_model = {
        "model_id": "selected_model_v1",
        "model_version": "v1",
        "source_candidate_id": "lightgbm_weighted_v1",
        "model_key": "lightgbm",
        "display_name": "LightGBM (Weighted) [sigmoid]",
        "imbalance_strategy": "scale_pos_weight=1290.57",
        "requires_scaling": False,
        "calibration_method": "sigmoid",
        "selected_threshold": 0.42,
        "training_duration_seconds": 3.4,
        "artifact_size_mb": 0.42,
        "artifact_sha256": "deadbeef",
        "validation_metrics": sample_metrics,
        "test_metrics": sample_metrics,
        "inference_benchmark": sample_bench,
    }
    candidate_row = {
        "model_id": "lightgbm_weighted_v1",
        "model_key": "lightgbm",
        "display_name": "LightGBM (Weighted)",
        "imbalance_strategy": "scale_pos_weight=1290.57",
        "requires_scaling": False,
        "best_params": {"n_estimators": 150},
        "training_duration_seconds": 3.4,
        "artifact_size_mb": 0.4,
        "validation_metrics": sample_metrics,
        "inference_benchmark": sample_bench,
    }

    (mdir / "registry.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-28T00:00:00Z",
                "profile": "lightweight",
                "dataset_version": "paysim-lightweight-v1",
                "feature_version": "v1",
                "selected_model_id": "selected_model_v1",
                "selected_candidate_id": "lightgbm_weighted_v1",
                "selected_model": selected_model,
                "models": [candidate_row],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "model_comparison.json").write_text(
        json.dumps(
            {
                "dataset_version": "paysim-lightweight-v1",
                "feature_version": "v1",
                "selection_criterion": "Highest validation PR-AUC",
                "selected_candidate_id": "lightgbm_weighted_v1",
                "selected_model": selected_model,
                "models": [candidate_row],
                "validation_curves": {
                    "LightGBM (Weighted)": {
                        "pr_curve": [{"recall": 0.0, "precision": 1.0}],
                        "roc_curve": [{"fpr": 0.0, "tpr": 0.0}],
                    }
                },
                "test_curves": {
                    "pr_curve": [{"recall": 0.0, "precision": 1.0}],
                    "roc_curve": [{"fpr": 0.0, "tpr": 0.0}],
                },
            }
        ),
        encoding="utf-8",
    )
    (rdir / "ablation_results.json").write_text(
        json.dumps(
            {
                "base_model": "lightgbm",
                "groups": [
                    {
                        "group_name": "A_transaction_baseline",
                        "base_model": "lightgbm",
                        "feature_count": 17,
                        "training_duration_seconds": 1.2,
                        "validation_pr_auc": 0.65,
                        "validation_roc_auc": 0.91,
                        "validation_f1": 0.55,
                        "validation_brier": 0.002,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sweep_pt = {
        "threshold": 0.42,
        "precision": 0.8,
        "recall": 0.85,
        "f1_score": 0.824,
        "fpr": 0.0004,
        "predicted_alerts": 15,
        "missed_fraud": 2,
        "expected_cost_loss": 52.0,
    }
    (rdir / "threshold_analysis.json").write_text(
        json.dumps(
            {
                "selection_policy": "Minimize expected cost",
                "cost_fp": 1.0,
                "cost_fn": 25.0,
                "selected_threshold": 0.42,
                "selected_validation_metrics": sweep_pt,
                "best_f1_threshold": 0.42,
                "best_f1_validation_metrics": sweep_pt,
                "default_05_validation_metrics": sweep_pt,
                "sweep": [sweep_pt],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "calibration_report.json").write_text(
        json.dumps(
            {
                "best_method": "sigmoid",
                "selection_criterion": "Lowest validation Brier score",
                "methods": {
                    "sigmoid": {
                        "brier_score": 0.0012,
                        "mean_abs_calibration_error": 0.001,
                        "mean_predicted_prob": 0.0009,
                        "observed_positive_rate": 0.0004,
                        "reliability_bins": [{"mean_predicted": 0.01, "fraction_positive": 0.01}],
                    }
                },
                "note": "PaySim simulated probabilities.",
            }
        ),
        encoding="utf-8",
    )
    err_split = {
        "split": "test",
        "threshold": 0.42,
        "total_rows": 41485,
        "tp_count": 10,
        "fp_count": 3,
        "fn_count": 2,
        "fp_mean_prob": 0.55,
        "fn_mean_prob": 0.21,
        "by_transaction_type": [
            {"type": "TRANSFER", "total": 4000, "actual_fraud": 7, "tp": 5, "fp": 1, "fn": 2}
        ],
        "by_amount_bucket": [],
        "cold_start_breakdown": {},
        "limitations": ["PaySim is simulated."],
    }
    (rdir / "error_analysis.json").write_text(
        json.dumps({"validation": err_split, "test": err_split}),
        encoding="utf-8",
    )
    (rdir / "inference_benchmarks.json").write_text(
        json.dumps(
            {
                "profile": "lightweight",
                "total_pipeline_duration_seconds": 12.5,
                "peak_traced_memory_mb": 210.4,
                "split_sizes": {"train": 182111, "validation": 37515, "test": 41485},
                "models": [
                    {
                        "model_id": "lightgbm_weighted_v1",
                        "display_name": "LightGBM (Weighted)",
                        "training_duration_seconds": 3.4,
                        "artifact_size_mb": 0.4,
                        **sample_bench,
                    }
                ],
                "selected_model_test_latency": sample_bench,
                "figures": ["reports/models/figures/01_model_performance_comparison.png"],
                "measured_at_utc": "2026-12-28T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    custom_settings = test_settings.model_copy(update={"dataset_artifacts_root": str(root)})
    app = create_app(custom_settings)
    with TestClient(app) as local_client:
        headers = _auth_headers(
            local_client, seeded_users["auditor"]["username"], seeded_users["auditor"]["password"]
        )
        assert local_client.get("/api/v1/models/status", headers=headers).json()["trained"] is True
        assert (
            local_client.get("/api/v1/models/versions", headers=headers).json()[
                "selected_candidate_id"
            ]
            == "lightgbm_weighted_v1"
        )
        assert (
            local_client.get("/api/v1/models/metrics", headers=headers).json()["selected_model"][
                "selected_threshold"
            ]
            == 0.42
        )
        assert (
            len(local_client.get("/api/v1/models/comparison", headers=headers).json()["models"])
            == 1
        )
        assert (
            local_client.get("/api/v1/models/evaluation", headers=headers).json()["calibration"][
                "best_method"
            ]
            == "sigmoid"
        )
        assert (
            local_client.get("/api/v1/models/threshold-analysis", headers=headers).json()[
                "selected_threshold"
            ]
            == 0.42
        )
        assert (
            local_client.get("/api/v1/models/ablation", headers=headers).json()["base_model"]
            == "lightgbm"
        )
        assert (
            local_client.get("/api/v1/models/benchmarks", headers=headers).json()["split_sizes"][
                "test"
            ]
            == 41485
        )
