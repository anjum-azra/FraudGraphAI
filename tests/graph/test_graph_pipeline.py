"""Automated unit, pattern, anti-leakage, and graph ML tests for Module 6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from graph.evaluation import run_module6_graph_pipeline, run_synthetic_graph_pattern_suite
from graph.features import GRAPH_FEATURE_NAMES, GraphFeatureExtractor
from graph.investigation import investigate_account_neighborhood
from graph.patterns import detect_suspicious_patterns, discover_fraud_ring_candidates
from graph.store import NetworkXGraphStore
from ml.features.preprocessing import FeaturePreprocessor


def test_multidigraph_edge_preservation_and_weighted_degrees() -> None:
    """Verify NetworkXGraphStore preserves repeated edges and exact weighted volumes."""
    store = NetworkXGraphStore()
    store.add_transaction(tx_id=1, step=1, tx_type="TRANSFER", amount=100.0, orig="A", dest="B")
    store.add_transaction(tx_id=2, step=1, tx_type="TRANSFER", amount=250.0, orig="A", dest="B")
    store.add_transaction(tx_id=3, step=2, tx_type="CASH_OUT", amount=80.0, orig="B", dest="A")

    assert store.multigraph.number_of_edges("A", "B") == 2
    assert store.agg_digraph.number_of_edges() == 2
    assert store.node_out_volume["A"] == 350.0
    assert store.node_in_volume["A"] == 80.0
    assert store.node_in_count["B"] == 2

    snap = store.compute_snapshot(at_step=2)
    assert snap.scc_size["A"] == 2
    assert snap.wcc_size["A"] == 2
    assert snap.pagerank["A"] > 0.0


def test_synthetic_pattern_suite_and_bounded_investigation() -> None:
    """All 7 deterministic synthetic graph patterns must pass with zero normal false hits."""
    report = run_synthetic_graph_pattern_suite()
    assert report["correctly_detected"] == report["expected_patterns"]
    assert report["missed_patterns"] == []
    assert report["incorrect_normal_detections"] == 0

    # Test bounded multi-hop investigation & chronological path ordering
    store = NetworkXGraphStore()
    store.add_transaction(tx_id=10, step=1, tx_type="TRANSFER", amount=500.0, orig="X", dest="Y")
    store.add_transaction(tx_id=11, step=2, tx_type="TRANSFER", amount=450.0, orig="Y", dest="Z")
    store.add_transaction(tx_id=12, step=1, tx_type="PAYMENT", amount=10.0, orig="Z", dest="W")
    snap = store.compute_snapshot(at_step=2)
    pats = detect_suspicious_patterns(store)
    _ = discover_fraud_ring_candidates(store, pats)

    inv = investigate_account_neighborhood(
        account_id="X",
        store=store,
        snapshot=snap,
        patterns=pats,
        hops=2,
        max_nodes=10,
        max_edges=10,
    )
    assert inv["found"] is True
    assert len(inv["nodes"]) <= 10
    assert any(p["accounts"] == ["X", "Y", "Z"] for p in inv["chronological_paths"])
    # Step 1 edge Z->W after Step 2 edge Y->Z must NOT form a chronological path Y->Z->W
    assert not any(p["accounts"] == ["Y", "Z", "W"] for p in inv["chronological_paths"])


def test_strict_causal_graph_feature_anti_leakage() -> None:
    """Verify future edges, future labels, intra-step shuffles, and current edges never leak."""
    base_df = pd.DataFrame(
        [
            {
                "tx_id": 1,
                "step": 1,
                "type": "TRANSFER",
                "amount": 100.0,
                "nameOrig": "A",
                "nameDest": "B",
                "isFraud": 0,
            },
            {
                "tx_id": 2,
                "step": 1,
                "type": "TRANSFER",
                "amount": 200.0,
                "nameOrig": "C",
                "nameDest": "A",
                "isFraud": 0,
            },
            {
                "tx_id": 3,
                "step": 2,
                "type": "TRANSFER",
                "amount": 300.0,
                "nameOrig": "A",
                "nameDest": "D",
                "isFraud": 0,
            },
            {
                "tx_id": 4,
                "step": 2,
                "type": "TRANSFER",
                "amount": 400.0,
                "nameOrig": "B",
                "nameDest": "D",
                "isFraud": 0,
            },
        ]
    )

    ext1 = GraphFeatureExtractor()
    f_base, _, _ = ext1.transform_dataframe_chronologically(base_df)
    assert list(f_base.columns) == list(GRAPH_FEATURE_NAMES)

    # Same-step rows in step 1 must see cold-start zeros (no intra-step leakage!)
    assert float(f_base.iloc[0]["orig_graph_out_degree"]) == 0.0
    assert float(f_base.iloc[1]["dest_graph_in_degree"]) == 0.0

    # 1. Appending future step-3 edge & changing future fraud label must NOT change steps 1-2
    future_df = pd.concat(
        [
            base_df.assign(isFraud=1),
            pd.DataFrame(
                [
                    {
                        "tx_id": 5,
                        "step": 3,
                        "type": "TRANSFER",
                        "amount": 9999.0,
                        "nameOrig": "D",
                        "nameDest": "A",
                        "isFraud": 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    f_future, _, _ = GraphFeatureExtractor().transform_dataframe_chronologically(future_df)
    pd.testing.assert_frame_equal(
        f_base.reset_index(drop=True), f_future.iloc[:4].reset_index(drop=True)
    )

    # 2. Shuffling rows inside step 2 must produce identical graph features keyed by tx_id
    shuffled_df = pd.concat([base_df.iloc[:2], base_df.iloc[[3, 2]]], ignore_index=True)
    f_shuf, _, _ = GraphFeatureExtractor().transform_dataframe_chronologically(shuffled_df)
    pd.testing.assert_frame_equal(
        f_base.iloc[[2, 3]].reset_index(drop=True),
        f_shuf.iloc[[3, 2]].reset_index(drop=True),
    )


def test_end_to_end_graph_pipeline_and_test_isolation(tmp_path: Path) -> None:
    """Inverting held-out test labels must not change Feature Set E or Validation model results."""

    def _build_fixture(root: Path, *, flip_test: bool) -> Path:
        rng = np.random.default_rng(11)
        fdir = root / "data" / "processed" / "features" / "v1"
        pdir = root / "artifacts" / "preprocessing"
        rdir_raw = root / "data" / "processed"
        cdir = root / "configs"
        for d in (fdir, pdir, rdir_raw, cdir):
            d.mkdir(parents=True, exist_ok=True)

        m3_cols = [
            "transaction_amount",
            "origin_balance_before",
            "previous_pair_transaction_count",
            "previous_pair_total_amount",
            "previous_pair_mean_amount",
            "time_since_previous_pair_transaction",
            "first_time_relationship_indicator",
            "previous_reverse_direction_transaction_count",
            "origin_counterparty_diversity",
            "destination_sender_diversity",
        ]

        def _make_part(
            n: int, step_start: int, step_end: int, base_tx_id: int, invert: bool = False
        ):
            steps = np.linspace(step_start, step_end, n, dtype=np.int32)
            amt = rng.normal(loc=100.0, scale=30.0, size=n)
            bal = rng.normal(loc=250.0, scale=50.0, size=n)
            y = np.zeros(n, dtype=np.int8)
            y[:6] = 1
            amt[:6] = 500.0
            if invert:
                y = 1 - y
            feat = pd.DataFrame(
                {
                    c: (
                        amt
                        if c == "transaction_amount"
                        else bal
                        if c == "origin_balance_before"
                        else np.zeros(n)
                    )
                    for c in m3_cols
                }
            )
            origs = [f"C_O_{i % 12}" for i in range(n)]
            dests = [f"C_D_{(i + 1) % 12}" for i in range(n)]
            raw = pd.DataFrame(
                {
                    "step": steps,
                    "type": ["TRANSFER"] * n,
                    "amount": np.maximum(amt, 1.0),
                    "nameOrig": origs,
                    "oldbalanceOrg": np.maximum(bal, 0.0),
                    "newbalanceOrig": np.zeros(n),
                    "nameDest": dests,
                    "oldbalanceDest": np.zeros(n),
                    "newbalanceDest": np.zeros(n),
                    "isFraud": y,
                    "isFlaggedFraud": np.zeros(n, dtype=np.int8),
                }
            )
            meta = pd.DataFrame(
                {
                    "tx_id": np.arange(base_tx_id, base_tx_id + n, dtype=np.int64),
                    "step": steps,
                    "nameOrig": origs,
                    "nameDest": dests,
                    "isFraud": y,
                }
            )
            return feat, raw, meta

        Xtr, rtr, mtr = _make_part(90, 1, 5, 0)
        Xva, rva, mva = _make_part(50, 6, 7, 90)
        Xte, rte, mte = _make_part(50, 8, 9, 140, invert=flip_test)

        prep = FeaturePreprocessor(numeric_columns=m3_cols, scale_numeric=True)
        t_tr = pd.Series(["TRANSFER"] * len(Xtr))
        t_va = pd.Series(["TRANSFER"] * len(Xva))
        t_te = pd.Series(["TRANSFER"] * len(Xte))
        prep.fit(Xtr, t_tr)
        prep.transform(Xtr, t_tr, apply_scaling=True).to_parquet(
            fdir / "train.parquet", index=False
        )
        prep.transform(Xva, t_va, apply_scaling=True).to_parquet(
            fdir / "validation.parquet", index=False
        )
        prep.transform(Xte, t_te, apply_scaling=True).to_parquet(fdir / "test.parquet", index=False)
        prep.save_artifacts(pdir)

        mtr.to_parquet(fdir / "train_metadata.parquet", index=False)
        mva.to_parquet(fdir / "validation_metadata.parquet", index=False)
        mte.to_parquet(fdir / "test_metadata.parquet", index=False)
        rtr.to_parquet(rdir_raw / "train.parquet", index=False)
        rva.to_parquet(rdir_raw / "val.parquet", index=False)
        rte.to_parquet(rdir_raw / "test.parquet", index=False)

        all_cols = list(prep.feature_names_out or [])
        manifest = {
            "feature_version": "v1",
            "dataset_version": "graph-fixture-v1",
            "paths": {
                "train_features": "data/processed/features/v1/train.parquet",
                "validation_features": "data/processed/features/v1/validation.parquet",
                "test_features": "data/processed/features/v1/test.parquet",
                "train_metadata": "data/processed/features/v1/train_metadata.parquet",
                "validation_metadata": "data/processed/features/v1/validation_metadata.parquet",
                "test_metadata": "data/processed/features/v1/test_metadata.parquet",
            },
            "artifacts": {
                "preprocessing_pipeline": "artifacts/preprocessing/preprocessing_pipeline.joblib"
            },
        }
        registry = {
            "version": "v1",
            "groups": {
                "A_transaction_baseline": {
                    "features": ["transaction_amount", "origin_balance_before"]
                },
                "D_relationship_enhanced": {"features": all_cols},
            },
        }
        (fdir / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (fdir / "feature_registry.json").write_text(json.dumps(registry), encoding="utf-8")

        cfg = {
            "random_seed": 42,
            "profile": "test-fixture",
            "paths": {
                "raw_train": "data/processed/train.parquet",
                "raw_val": "data/processed/val.parquet",
                "raw_test": "data/processed/test.parquet",
                "feature_manifest": "data/processed/features/v1/feature_manifest.json",
                "feature_registry": "data/processed/features/v1/feature_registry.json",
                "preprocessing_pipeline": "artifacts/preprocessing/preprocessing_pipeline.joblib",
                "graph_dir": "artifacts/graph",
                "graph_features_dir": "data/processed/features/v1_graph",
                "graph_models_dir": "artifacts/models_graph",
                "reports_dir": "reports/graph",
                "figures_dir": "reports/graph/figures",
            },
            "temporal": {
                "windows_hours": [24, 72, 168],
                "snapshot_interval_steps": 1,
                "hub_neighbor_cap": 20,
            },
            "patterns": {
                "rule_version": "graph-rules-v1",
                "fan_in_min_senders": 3,
                "fan_out_min_receivers": 3,
                "max_cycle_length": 4,
                "max_cycles_scanned": 20,
                "rapid_multihop_max_step_gap": 2,
                "min_reciprocal_tx": 2,
                "dense_community_min_nodes": 3,
                "dense_community_min_density": 0.25,
                "passthrough_min_tx": 3,
                "passthrough_min_ratio": 0.7,
            },
            "ml_comparison": {
                "model_key": "xgboost",
                "n_jobs": 1,
                "cv_splits": 2,
                "hpo_n_iter": 2,
                "cost_fp": 1.0,
                "cost_fn": 25.0,
            },
        }
        cfg_p = cdir / "graph.yaml"
        cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return cfg_p

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    cfg_a = _build_fixture(dir_a, flip_test=False)
    cfg_b = _build_fixture(dir_b, flip_test=True)

    res_a = run_module6_graph_pipeline(config_path=cfg_a, root_dir=dir_a)
    res_b = run_module6_graph_pipeline(config_path=cfg_b, root_dir=dir_b)

    assert (
        res_a["model_comparison"][3]["validation_metrics"]
        == res_b["model_comparison"][3]["validation_metrics"]
    )
    assert (
        res_a["model_comparison"][3]["test_metrics"]["pr_auc"]
        != res_b["model_comparison"][3]["test_metrics"]["pr_auc"]
    )
    assert res_a["manifest"]["total_feature_set_e_count"] == len(GRAPH_FEATURE_NAMES) + 15
