"""Tests for Module 3 read-only feature analytics endpoints."""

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


def test_feature_endpoints_require_auth_and_handle_missing_artifacts(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Unauthenticated requests fail with 401; missing artifacts return generated=False / 404."""
    assert client.get("/api/v1/features/status").status_code == 401

    headers = _auth_headers(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    status_res = client.get("/api/v1/features/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["generated"] is False

    summary_res = client.get("/api/v1/features/summary", headers=headers)
    assert summary_res.status_code == 404
    assert summary_res.json()["error"]["code"] == "FEATURE_ARTIFACT_NOT_FOUND"


def test_feature_endpoints_serve_generated_artifacts(
    tmp_path: Path,
    migrated_db: str,
    test_settings: Settings,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """All 6 /api/v1/features/* endpoints return validated JSON when artifacts exist."""
    root = tmp_path / "feat_root"
    fdir = root / "data" / "processed" / "features" / "v1"
    rdir = root / "reports" / "features"
    fdir.mkdir(parents=True)
    rdir.mkdir(parents=True)

    for pq in ("train.parquet", "validation.parquet", "test.parquet"):
        (fdir / pq).write_bytes(b"PAR1")

    (fdir / "feature_manifest.json").write_text(
        json.dumps(
            {
                "feature_version": "v1",
                "dataset_version": "paysim-lightweight",
                "original_dataset_sha256": "abc123",
                "preprocessing_version": "sklearn-ohe-median-scaler-v1",
                "feature_count": 100,
                "row_counts": {"train": 1000, "validation": 200, "test": 200},
                "profile": "lightweight",
                "generated_at_utc": "2026-12-28T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    (fdir / "feature_registry.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "feature_count": 1,
                "features": [
                    {
                        "name": "transaction_amount",
                        "category": "transaction",
                        "description": "Raw amount",
                        "formula": "amount",
                        "dtype": "float64",
                        "historical_window": "current_pre_tx",
                        "leakage_risk": "low",
                    }
                ],
                "groups": {
                    "A_transaction_baseline": {
                        "description": "Baseline",
                        "feature_count": 1,
                        "features": ["transaction_amount"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (rdir / "feature_quality.json").write_text(
        json.dumps(
            {
                "partition": "train",
                "row_count": 1000,
                "feature_count": 1,
                "missing_value_pct": {},
                "infinite_value_counts": {},
                "constant_features": [],
                "near_constant_features": [],
                "duplicate_feature_pairs": [],
                "high_correlation_pairs": [],
                "cold_start_stats": {
                    "origin_cold_start_pct": 99.0,
                    "destination_cold_start_pct": 60.0,
                },
                "group_dimensionality": {"A_transaction_baseline": 1},
                "top_training_spearman_associations": [],
                "sample_numeric_distributions": {},
                "zero_sparsity_pct_top15": {},
                "note": "test",
            }
        ),
        encoding="utf-8",
    )
    (rdir / "feature_benchmarks.json").write_text(
        json.dumps(
            {
                "profile": "lightweight",
                "feature_version": "v1",
                "transactions_processed": 1400,
                "split_counts": {"train": 1000, "validation": 200, "test": 200},
                "generated_feature_count": 100,
                "execution_duration_seconds": 1.5,
                "throughput_tx_per_second": 933.33,
                "peak_traced_memory_mb": 12.4,
                "state_summary": {"tracked_accounts": 500},
                "output_sizes_mb": {"train_features": 0.5},
                "measured_at_utc": "2026-12-28T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    custom_settings = test_settings.model_copy(update={"dataset_artifacts_root": str(root)})
    with TestClient(create_app(custom_settings)) as custom_client:
        headers = _auth_headers(
            custom_client,
            seeded_users["auditor"]["username"],
            seeded_users["auditor"]["password"],
        )
        assert (
            custom_client.get("/api/v1/features/status", headers=headers).json()["generated"]
            is True
        )
        assert (
            custom_client.get("/api/v1/features/summary", headers=headers).json()["feature_count"]
            == 100
        )
        assert (
            len(custom_client.get("/api/v1/features/registry", headers=headers).json()["features"])
            == 1
        )
        assert (
            "A_transaction_baseline"
            in custom_client.get("/api/v1/features/groups", headers=headers).json()["groups"]
        )
        assert (
            custom_client.get("/api/v1/features/quality", headers=headers).json()["row_count"]
            == 1000
        )
        assert (
            custom_client.get("/api/v1/features/benchmarks", headers=headers).json()[
                "transactions_processed"
            ]
            == 1400
        )
