"""Tests for Module 5 read-only anomaly detection analytics endpoints."""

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


def test_anomaly_endpoints_require_auth_and_handle_missing_artifacts(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Unauthenticated calls return 401; missing artifacts return trained=False / 404."""
    assert client.get("/api/v1/anomaly/status").status_code == 401

    headers = _auth_headers(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    status_res = client.get("/api/v1/anomaly/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["trained"] is False

    summary_res = client.get("/api/v1/anomaly/summary", headers=headers)
    assert summary_res.status_code == 404
    assert summary_res.json()["error"]["code"] == "ANOMALY_ARTIFACT_NOT_FOUND"


def test_anomaly_endpoints_serve_generated_artifacts(
    tmp_path: Path,
    migrated_db: str,
    test_settings: Settings,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """All 8 /api/v1/anomaly/* endpoints return validated JSON when artifacts exist."""
    root = tmp_path / "anom_root"
    adir = root / "artifacts" / "anomaly"
    sel_dir = adir / "selected_anomaly_v1"
    rdir = root / "reports" / "anomaly"
    sel_dir.mkdir(parents=True)
    rdir.mkdir(parents=True)

    (sel_dir / "detector.joblib").write_bytes(b"JOBLIB")

    sample_metrics = {
        "threshold": 0.985,
        "pr_auc": 0.35,
        "pr_auc_definition": "sklearn.metrics.average_precision_score",
        "roc_auc": 0.88,
        "precision": 0.04,
        "recall": 0.5,
        "f1_score": 0.074,
        "accuracy": 0.99,
        "balanced_accuracy": 0.745,
        "fpr": 0.009,
        "fnr": 0.5,
        "brier_score": 0.01,
        "expected_cost_loss": 500.0,
        "cost_fp": 1.0,
        "cost_fn": 25.0,
        "predicted_alerts": 350,
        "missed_fraud": 6,
        "confusion_matrix": {"tp": 6, "fp": 344, "tn": 41129, "fn": 6},
    }
    sample_bench = {
        "batch_rows": 41485,
        "batch_duration_ms": 120.0,
        "batch_throughput_tx_per_sec": 345708.0,
        "single_samples": 200,
        "latency_p50_ms": 1.8,
        "latency_p95_ms": 2.9,
        "latency_p99_ms": 4.1,
    }
    selected_det = {
        "detector_id": "selected_anomaly_v1",
        "detector_version": "v1",
        "source_detector_id": "isolation_forest_v1",
        "detector_key": "isolation_forest",
        "display_name": "Isolation Forest (Unsupervised)",
        "requires_scaling": False,
        "selected_threshold": 98.5,
        "training_duration_seconds": 1.5,
        "artifact_size_mb": 0.45,
        "artifact_sha256": "deadbeef",
        "normalizer": {"train_p99": 98.5},
        "validation_metrics": sample_metrics,
        "test_metrics": sample_metrics,
        "inference_benchmark": sample_bench,
    }
    cand_row = {
        "detector_id": "isolation_forest_v1",
        "detector_key": "isolation_forest",
        "display_name": "Isolation Forest (Unsupervised)",
        "label_assisted_novelty": False,
        "requires_scaling": False,
        "train_rows_used": 182111,
        "training_duration_seconds": 1.5,
        "artifact_size_mb": 0.45,
        "default_train_p99_threshold": 98.5,
        "validation_metrics": sample_metrics,
        "inference_benchmark": sample_bench,
    }

    (adir / "registry.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-29T00:00:00Z",
                "profile": "lightweight",
                "dataset_version": "paysim-lightweight",
                "feature_version": "v1",
                "selected_detector_id": "selected_anomaly_v1",
                "selected_candidate_id": "isolation_forest_v1",
                "selected_detector": selected_det,
                "detectors": [cand_row],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "detector_comparison.json").write_text(
        json.dumps(
            {
                "dataset_version": "paysim-lightweight",
                "feature_version": "v1",
                "selection_criterion": "Highest validation PR-AUC",
                "selected_candidate_id": "isolation_forest_v1",
                "selected_detector": selected_det,
                "detectors": [cand_row],
                "validation_curves": {
                    "Isolation Forest (Unsupervised)": {
                        "pr_curve": [{"recall": 0.0, "precision": 1.0}],
                        "roc_curve": [{"fpr": 0.0, "tpr": 0.0}],
                    }
                },
                "feature_group_comparison": [
                    {
                        "group_name": "D_relationship_enhanced",
                        "feature_count": 113,
                        "training_duration_seconds": 1.5,
                        "validation_pr_auc": 0.35,
                        "validation_roc_auc": 0.88,
                        "validation_f1_at_p99": 0.074,
                        "validation_fpr_at_p99": 0.009,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dist_split = {
        "overall": {
            "count": 100,
            "mean": 20.0,
            "median": 18.0,
            "p95": 70.0,
            "p99": 98.5,
            "max": 100.0,
        },
        "genuine": {
            "count": 98,
            "mean": 19.0,
            "median": 17.5,
            "p95": 68.0,
            "p99": 97.0,
            "max": 100.0,
        },
        "fraud": {"count": 2, "mean": 82.0, "median": 82.0, "p95": 95.0, "p99": 99.0, "max": 99.0},
        "histogram": [{"bin_start": 0.0, "bin_end": 10.0, "count": 50}],
    }
    (rdir / "score_distributions.json").write_text(
        json.dumps(
            {
                "detector_id": "selected_anomaly_v1",
                "display_name": "Isolation Forest (Unsupervised)",
                "score_disclaimer": "Not a fraud probability.",
                "validation": dist_split,
                "test": dist_split,
            }
        ),
        encoding="utf-8",
    )
    row_pt = {
        "strategy": "grid",
        "threshold_score": 98.5,
        "precision": 0.04,
        "recall": 0.5,
        "f1_score": 0.074,
        "fpr": 0.009,
        "predicted_alerts": 350,
        "alert_rate_pct": 0.84,
        "missed_fraud": 6,
        "expected_cost_loss": 500.0,
    }
    (rdir / "threshold_analysis.json").write_text(
        json.dumps(
            {
                "selection_reason": "Lowest cost within budget",
                "cost_fp": 1.0,
                "cost_fn": 25.0,
                "max_alert_rate_pct": 1.0,
                "selected_threshold": 98.5,
                "selected_validation_metrics": row_pt,
                "capacity_budget_metrics": row_pt,
                "best_f1_metrics": row_pt,
                "training_percentile_strategies": [row_pt],
                "sweep": [row_pt],
            }
        ),
        encoding="utf-8",
    )
    ov_split = {
        "split": "test",
        "total_rows": 41485,
        "total_fraud": 12,
        "detected_by_both": 6,
        "detected_only_supervised": 6,
        "detected_only_anomaly": 0,
        "missed_by_both": 0,
        "supervised_alerts": 13,
        "anomaly_alerts": 350,
        "combined_union_alerts": 357,
        "supervised_fp": 1,
        "anomaly_fp": 344,
        "additional_genuine_fp_from_anomaly": 344,
        "additional_alert_volume_pct": 0.83,
        "justifies_additional_fp_at_25_to_1_cost": False,
        "assessment": "Caught 0 extra fraud while adding 344 FPs.",
    }
    (rdir / "supervised_vs_unsupervised.json").write_text(
        json.dumps(
            {
                "supervised_model": {"available": True, "model_id": "selected_model_v1"},
                "anomaly_detector": {
                    "detector_id": "selected_anomaly_v1",
                    "display_name": "Isolation Forest (Unsupervised)",
                    "threshold": 98.5,
                },
                "validation": ov_split,
                "test": ov_split,
            }
        ),
        encoding="utf-8",
    )
    (rdir / "anomaly_evaluation.json").write_text(
        json.dumps(
            {
                "profile": "lightweight",
                "total_pipeline_duration_seconds": 18.2,
                "peak_traced_memory_mb": 220.5,
                "split_sizes": {"train": 182111, "validation": 37515, "test": 41485},
                "selected_detector": selected_det,
                "validation_breakdown": {"by_transaction_type": [], "by_step": []},
                "test_breakdown": {"by_transaction_type": [], "by_step": []},
                "novel_behavior_experiments": {"is_synthetic": True, "scenarios": []},
                "limitations": ["Anomaly != fraud."],
                "figures": [],
                "measured_at_utc": "2026-12-29T00:00:00Z",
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
        assert local_client.get("/api/v1/anomaly/status", headers=headers).json()["trained"] is True
        assert (
            local_client.get("/api/v1/anomaly/versions", headers=headers).json()[
                "selected_candidate_id"
            ]
            == "isolation_forest_v1"
        )
        assert (
            local_client.get("/api/v1/anomaly/summary", headers=headers).json()["split_sizes"][
                "test"
            ]
            == 41485
        )
        assert (
            len(local_client.get("/api/v1/anomaly/comparison", headers=headers).json()["detectors"])
            == 1
        )
        assert (
            local_client.get("/api/v1/anomaly/distributions", headers=headers).json()["detector_id"]
            == "selected_anomaly_v1"
        )
        assert (
            local_client.get("/api/v1/anomaly/threshold-analysis", headers=headers).json()[
                "selected_threshold"
            ]
            == 98.5
        )
        assert (
            local_client.get("/api/v1/anomaly/supervised-comparison", headers=headers).json()[
                "test"
            ]["additional_genuine_fp_from_anomaly"]
            == 344
        )
        assert (
            local_client.get("/api/v1/anomaly/evaluation", headers=headers).json()[
                "novel_behavior_experiments"
            ]["is_synthetic"]
            is True
        )
