"""Tests for Module 6 authenticated graph intelligence & investigation endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from graph.features import GRAPH_FEATURE_NAMES, GraphFeatureExtractor, build_graph_feature_registry
from graph.patterns import detect_suspicious_patterns, discover_fraud_ring_candidates
from graph.store import NetworkXGraphStore


def _auth_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_graph_endpoints_require_auth_and_handle_missing_artifacts(
    client: TestClient,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """Unauthenticated requests fail with 401; missing artifacts return ready=False / 404."""
    assert client.get("/api/v1/graph/status").status_code == 401

    headers = _auth_headers(
        client, seeded_users["analyst"]["username"], seeded_users["analyst"]["password"]
    )
    status_res = client.get("/api/v1/graph/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["ready"] is False

    summary_res = client.get("/api/v1/graph/summary", headers=headers)
    assert summary_res.status_code == 404
    assert summary_res.json()["error"]["code"] == "GRAPH_ARTIFACT_NOT_FOUND"


def test_graph_endpoints_serve_cached_index_and_investigations(
    tmp_path: Path,
    migrated_db: str,
    test_settings: Settings,
    seeded_users: dict[str, dict[str, str]],
) -> None:
    """All 10 /api/v1/graph/* endpoints serve valid bounded responses."""
    root = tmp_path / "graph_root"
    gdir = root / "artifacts" / "graph"
    fdir = root / "data" / "processed" / "features" / "v1_graph"
    rdir = root / "reports" / "graph"
    for d in (gdir, fdir, rdir):
        d.mkdir(parents=True, exist_ok=True)

    store = NetworkXGraphStore()
    store.add_transaction(
        tx_id=101, step=1, tx_type="TRANSFER", amount=5000.0, orig="ACC_A", dest="ACC_B"
    )
    store.add_transaction(
        tx_id=102, step=1, tx_type="TRANSFER", amount=4900.0, orig="ACC_B", dest="ACC_C"
    )
    store.add_transaction(
        tx_id=103, step=2, tx_type="TRANSFER", amount=4800.0, orig="ACC_C", dest="ACC_A"
    )
    snap = store.compute_snapshot(at_step=2)
    pats = detect_suspicious_patterns(store, cfg={"max_cycle_length": 4})
    rings = discover_fraud_ring_candidates(store, pats, min_accounts=3)
    tx_lookup = {
        "101": {
            "tx_id": "101",
            "step": 1,
            "type": "TRANSFER",
            "amount": 5000.0,
            "nameOrig": "ACC_A",
            "nameDest": "ACC_B",
        }
    }
    joblib.dump(
        {
            "store": store,
            "snapshot": snap,
            "patterns": pats,
            "rings": rings,
            "tx_lookup": tx_lookup,
            "extractor": GraphFeatureExtractor(),
        },
        gdir / "graph_snapshot_index.joblib",
    )

    (gdir / "manifest.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-29T00:00:00Z",
                "profile": "lightweight",
                "dataset_version": "paysim-lightweight",
                "feature_version": "v1_graph",
                "graph_nodes": 3,
                "graph_agg_edges": 3,
                "graph_multi_edges": 3,
                "new_graph_features_count": len(GRAPH_FEATURE_NAMES),
                "total_feature_set_e_count": 143,
                "pattern_candidates_count": len(pats),
                "pattern_counts_by_type": {"circular_transfer": 1},
                "fraud_ring_candidates_count": len(rings),
                "default_sample_account": "ACC_A",
                "index_size_mb": 0.01,
                "limitations": ["Structural adjacency != proof of fraud."],
            }
        ),
        encoding="utf-8",
    )
    (fdir / "graph_feature_registry.json").write_text(
        json.dumps(
            {
                "version": "v1_graph",
                "base_feature_count": 113,
                "new_graph_feature_count": len(GRAPH_FEATURE_NAMES),
                "total_feature_set_e_count": 143,
                "features": build_graph_feature_registry(),
            }
        ),
        encoding="utf-8",
    )
    (rdir / "patterns.json").write_text(
        json.dumps({"total": len(pats), "items": [p.to_dict() for p in pats]}),
        encoding="utf-8",
    )
    (rdir / "rings.json").write_text(
        json.dumps({"total": len(rings), "items": [r.to_dict() for r in rings]}),
        encoding="utf-8",
    )
    sample_m = {
        "threshold": 0.3,
        "pr_auc": 0.85,
        "pr_auc_definition": "sklearn.metrics.average_precision_score",
        "roc_auc": 0.96,
        "precision": 0.85,
        "recall": 0.9,
        "f1_score": 0.87,
        "accuracy": 0.999,
        "balanced_accuracy": 0.95,
        "fpr": 0.0001,
        "fnr": 0.1,
        "brier_score": 0.001,
        "expected_cost_loss": 25.0,
        "cost_fp": 1.0,
        "cost_fn": 25.0,
        "predicted_alerts": 12,
        "missed_fraud": 1,
        "confusion_matrix": {"tp": 11, "fp": 1, "tn": 41472, "fn": 1},
    }
    (rdir / "graph_model_comparison.json").write_text(
        json.dumps(
            {
                "base_model": "xgboost",
                "validation_pr_auc_delta_c_to_d": 0.02,
                "test_pr_auc_delta_c_to_d": 0.01,
                "extra_test_tp_detected": 0,
                "verdict": "Graph features yielded +0.02 Val PR-AUC.",
                "experiments": [
                    {
                        "experiment": "Exp D: + M6 Graph Features (Set E)",
                        "model_id": "exp_d_v1",
                        "model_key": "xgboost",
                        "feature_count": 143,
                        "training_duration_seconds": 5.0,
                        "avg_inference_ms_per_tx": 0.02,
                        "selected_threshold": 0.3,
                        "validation_metrics": sample_m,
                        "test_metrics": sample_m,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "graph_benchmarks.json").write_text(
        json.dumps(
            {
                "profile": "lightweight",
                "graph_feature_build_seconds": 2.1,
                "pattern_detection_seconds": 0.4,
                "ml_experiments_seconds": 10.0,
                "total_pipeline_duration_seconds": 12.5,
                "peak_traced_memory_mb": 120.0,
                "sample_investigation_account": "ACC_A",
                "sample_investigation_latency_ms": 1.2,
                "graph_index_size_mb": 0.01,
                "split_stats": {},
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
        assert local_client.get("/api/v1/graph/status", headers=headers).json()["ready"] is True
        assert local_client.get("/api/v1/graph/summary", headers=headers).json()["graph_nodes"] == 3
        inv = local_client.get("/api/v1/graph/investigate/ACC_A?hops=2", headers=headers)
        assert inv.status_code == 200
        assert inv.json()["found"] is True
        assert len(inv.json()["nodes"]) == 3
        assert (
            local_client.get("/api/v1/graph/relationships/ACC_A", headers=headers).json()[
                "relationship_summary"
            ]["scc_size"]
            == 3
        )
        assert len(local_client.get("/api/v1/graph/patterns", headers=headers).json()["items"]) >= 1
        assert len(local_client.get("/api/v1/graph/rings", headers=headers).json()["items"]) >= 1
        ev = local_client.get("/api/v1/graph/evidence/101", headers=headers)
        assert ev.status_code == 200
        assert ev.json()["nameOrig"] == "ACC_A"
        assert local_client.get("/api/v1/graph/evidence/999999", headers=headers).status_code == 404
        assert local_client.get("/api/v1/graph/feature-registry", headers=headers).json()[
            "new_graph_feature_count"
        ] == len(GRAPH_FEATURE_NAMES)
        assert (
            local_client.get("/api/v1/graph/model-comparison", headers=headers).json()["base_model"]
            == "xgboost"
        )
        assert (
            local_client.get("/api/v1/graph/benchmarks", headers=headers).json()[
                "sample_investigation_account"
            ]
            == "ACC_A"
        )
