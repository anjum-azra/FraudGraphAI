"""Tests for Module 2 read-only dataset analytics FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _make_auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_dataset_endpoints_require_auth_and_handle_missing_artifacts(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Unauthenticated calls return 401; missing artifacts return processed=False / 404."""
    assert client.get("/api/v1/datasets/status").status_code == 401

    headers = _make_auth_header(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    status_res = client.get("/api/v1/datasets/status", headers=headers)
    assert status_res.status_code == 200
    body = status_res.json()
    assert body["dataset_name"] == "paysim"
    assert body["is_synthetic"] is True
    assert body["processed"] is False

    summary_res = client.get("/api/v1/datasets/summary", headers=headers)
    assert summary_res.status_code == 404
    assert summary_res.json()["error"]["code"] == "DATASET_ARTIFACT_NOT_FOUND"


def test_dataset_endpoints_serve_generated_artifacts(
    tmp_path: Path,
    migrated_db: str,
    test_settings: Settings,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """When Module 2 artifacts exist, all 6 read-only endpoints return validated payloads."""
    # Point dataset_artifacts_root to isolated temp directory with synthetic test artifacts
    root = tmp_path / "artifacts_root"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "data.yaml").write_text(
        Path("configs/data.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (root / "data" / "metadata").mkdir(parents=True)
    (root / "reports" / "data_quality").mkdir(parents=True)
    (root / "reports" / "eda").mkdir(parents=True)

    (root / "data" / "metadata" / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "profile": "lightweight",
                "source_sha256": "deadbeef",
                "retained_rows": 50,
                "raw_rows_scanned": 50,
                "sampling_method": "contiguous_earliest_time_step_groups",
                "ingested_at_utc": "2026-12-28T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    (root / "reports" / "data_quality" / "quality_report.json").write_text(
        json.dumps(
            {
                "dataset_label": "PaySim (Test)",
                "total_rows": 50,
                "total_columns": 11,
                "validation_passed": True,
                "hard_error_count": 0,
                "invalid_data": {},
                "valid_unusual_data": {
                    "exact_duplicate_rows": 0,
                    "exact_duplicate_pct": 0.0,
                    "zero_amount_rows": 0,
                    "zero_amount_pct": 0.0,
                },
                "potential_fraud_indicators": {
                    "transfer_or_cash_out_rows": 20,
                    "transfer_or_cash_out_pct": 40.0,
                    "full_origin_balance_drain_rows": 6,
                    "full_origin_balance_drain_pct": 12.0,
                },
                "simulator_behavior": {
                    "origin_balance_math_mismatch_rows": 0,
                    "origin_balance_math_mismatch_pct": 0.0,
                    "dest_balance_math_mismatch_rows": 0,
                    "dest_balance_math_mismatch_pct": 0.0,
                    "merchant_dest_zero_balance_rows": 10,
                    "merchant_dest_zero_balance_pct": 20.0,
                    "note": "test",
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "reports" / "eda" / "graph_exploration.json").write_text(
        json.dumps({"unique_nodes": 10}), encoding="utf-8"
    )
    (root / "reports" / "eda" / "eda_summary.json").write_text(
        json.dumps(
            {
                "overview": {
                    "dataset_label": "PaySim (Test)",
                    "total_transactions": 50,
                    "total_columns": 11,
                    "memory_usage_mb": 0.01,
                    "unique_orig_accounts": 12,
                    "unique_dest_accounts": 8,
                    "step_min": 1,
                    "step_max": 10,
                    "unique_steps": 10,
                    "missing_values_total": 0,
                    "duplicate_rows": 0,
                    "fraudulent_transactions": 6,
                    "genuine_transactions": 44,
                    "overall_fraud_rate": 0.12,
                    "overall_fraud_pct": 12.0,
                },
                "class_imbalance": {
                    "genuine_count": 44,
                    "fraud_count": 6,
                    "fraud_to_genuine_ratio": "1:7.3",
                    "fraud_prevalence_pct": 12.0,
                    "genuine_pct": 88.0,
                    "why_accuracy_is_misleading": "test",
                },
                "transaction_types": [
                    {
                        "type": "TRANSFER",
                        "transaction_count": 10,
                        "share_of_transactions_pct": 20.0,
                        "total_amount": 10000.0,
                        "average_amount": 1000.0,
                        "median_amount": 500.0,
                        "fraud_count": 6,
                        "within_type_fraud_rate_pct": 60.0,
                        "share_of_all_fraud_pct": 100.0,
                        "fraudulent_amount_sum": 9000.0,
                    }
                ],
                "amount_analysis": {
                    "min": 10.0,
                    "max": 15000.0,
                    "mean": 1000.0,
                    "median": 250.0,
                    "std": 500.0,
                    "quantiles": {"p95": 15000.0, "p99": 15000.0},
                    "high_value_above_p99_count": 0,
                    "fraud_amount_mean": 15000.0,
                    "fraud_amount_median": 15000.0,
                    "genuine_amount_mean": 200.0,
                    "genuine_amount_median": 100.0,
                },
                "temporal_analysis": {
                    "note": "Simulated hourly steps",
                    "step_count": 10,
                    "peak_volume_step": {
                        "step": 1,
                        "tx_count": 5,
                        "fraud_count": 0,
                        "fraud_rate_pct": 0.0,
                        "total_amount": 1000.0,
                    },
                    "peak_fraud_step": {
                        "step": 2,
                        "tx_count": 5,
                        "fraud_count": 1,
                        "fraud_rate_pct": 20.0,
                        "total_amount": 16000.0,
                    },
                    "unusual_volume_spike_steps": [],
                    "series": [
                        {
                            "step": 1,
                            "tx_count": 5,
                            "fraud_count": 0,
                            "fraud_rate_pct": 0.0,
                            "total_amount": 1000.0,
                        }
                    ],
                },
                "balance_analysis": {},
                "graph_exploration": {
                    "unique_nodes": 15,
                    "transaction_edges": 50,
                    "unique_account_relationships": 12,
                    "repeated_relationship_edges": 38,
                    "in_degree_distribution": {"max": 10.0},
                    "out_degree_distribution": {"max": 10.0},
                    "weakly_connected_components_count": 3,
                    "largest_wcc_size": 8,
                    "sampling": {"edges_loaded": 50},
                    "interpretation_note": "test",
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "data" / "metadata" / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": "paysim-lightweight",
                "source_sha256": "deadbeef",
                "created_at_utc": "2026-12-28T00:00:00Z",
                "split_config": {"method": "chronological_complete_step_groups"},
                "time_boundaries": {
                    "train_steps": [1, 7],
                    "val_steps": [8, 8],
                    "test_steps": [9, 10],
                },
                "partitions": {
                    "train": {
                        "name": "train",
                        "row_count": 35,
                        "row_share": 0.7,
                        "step_min": 1,
                        "step_max": 7,
                        "unique_steps": 7,
                        "fraud_count": 3,
                        "genuine_count": 32,
                        "fraud_rate": 0.0857,
                        "output_path": "train.parquet",
                    },
                    "val": {
                        "name": "val",
                        "row_count": 5,
                        "row_share": 0.1,
                        "step_min": 8,
                        "step_max": 8,
                        "unique_steps": 1,
                        "fraud_count": 1,
                        "genuine_count": 4,
                        "fraud_rate": 0.2,
                        "output_path": "val.parquet",
                    },
                    "test": {
                        "name": "test",
                        "row_count": 10,
                        "row_share": 0.2,
                        "step_min": 9,
                        "step_max": 10,
                        "unique_steps": 2,
                        "fraud_count": 2,
                        "genuine_count": 8,
                        "fraud_rate": 0.2,
                        "output_path": "test.parquet",
                    },
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    custom_settings = test_settings.model_copy(update={"dataset_artifacts_root": str(root)})
    with TestClient(create_app(custom_settings)) as custom_client:
        headers = _make_auth_header(
            custom_client,
            seeded_users["auditor"]["username"],
            seeded_users["auditor"]["password"],
        )
        assert (
            custom_client.get("/api/v1/datasets/status", headers=headers).json()["processed"]
            is True
        )
        assert (
            custom_client.get("/api/v1/datasets/summary", headers=headers).json()["overview"][
                "total_transactions"
            ]
            == 50
        )
        assert (
            custom_client.get("/api/v1/datasets/quality", headers=headers).json()[
                "validation_passed"
            ]
            is True
        )
        assert (
            len(
                custom_client.get("/api/v1/datasets/transaction-types", headers=headers).json()[
                    "items"
                ]
            )
            == 1
        )
        assert (
            custom_client.get("/api/v1/datasets/temporal-analysis", headers=headers).json()[
                "step_count"
            ]
            == 10
        )
        assert (
            "train"
            in custom_client.get("/api/v1/datasets/splits", headers=headers).json()["partitions"]
        )
