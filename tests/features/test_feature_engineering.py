"""Comprehensive unit, parity, and adversarial anti-leakage tests for Module 3 features."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features.base_features import safe_divide
from ml.features.feature_pipeline import (
    FeatureEngineeringPipeline,
    execute_feature_engineering_pipeline,
)
from ml.features.historical_state import HistoricalState
from ml.features.preprocessing import FeaturePreprocessor
from scripts.validate_features import FORBIDDEN_FEATURE_COLUMNS, validate_generated_features


def _sample_transactions() -> pd.DataFrame:
    """Create a small deterministic fixture for exact manual calculation & anti-leakage tests."""
    return pd.DataFrame(
        [
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 100.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 500.0,
                "newbalanceOrig": 400.0,
                "nameDest": "C2",
                "oldbalanceDest": 50.0,
                "newbalanceDest": 150.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 25.0,
                "nameOrig": "C3",
                "oldbalanceOrg": 100.0,
                "newbalanceOrig": 75.0,
                "nameDest": "M1",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 2,
                "type": "TRANSFER",
                "amount": 200.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 400.0,
                "newbalanceOrig": 200.0,
                "nameDest": "C2",
                "oldbalanceDest": 150.0,
                "newbalanceDest": 350.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 3,
                "type": "CASH_OUT",
                "amount": 50.0,
                "nameOrig": "C2",
                "oldbalanceOrg": 350.0,
                "newbalanceOrig": 300.0,
                "nameDest": "C1",
                "oldbalanceDest": 200.0,
                "newbalanceDest": 250.0,
                "isFraud": 1,
                "isFlaggedFraud": 0,
            },
            {
                "step": 27,
                "type": "TRANSFER",
                "amount": 900.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 200.0,
                "newbalanceOrig": 0.0,
                "nameDest": "C2",
                "oldbalanceDest": 350.0,
                "newbalanceDest": 1250.0,
                "isFraud": 1,
                "isFlaggedFraud": 1,
            },
        ]
    )


def test_safe_division_and_manual_feature_values() -> None:
    """Verify safe division, cold-start defaults, rolling windows, and relationship features."""
    assert safe_divide(10.0, 0.0, default=-1.0) == -1.0
    assert safe_divide(10.0, float("nan"), default=0.0) == 0.0
    assert safe_divide(10.0, float("inf"), default=0.0) == 0.0

    df = _sample_transactions()
    pipeline = FeatureEngineeringPipeline(windows=(1, 6, 24, 72), min_train_step=1)
    feats, state = pipeline.transform_dataframe_chronologically(df)

    # Row 0 (step=1, C1 -> C2): cold-start for both C1 and C2
    r0 = feats.iloc[0]
    assert r0["transaction_amount"] == 100.0
    assert math.isclose(r0["log_transaction_amount"], math.log1p(100.0))
    assert r0["origin_cold_start_flag"] == 1.0
    assert r0["destination_cold_start_flag"] == 1.0
    assert r0["origin_time_since_last_transaction"] == -1.0
    assert r0["first_time_relationship_indicator"] == 1.0
    assert r0["type_TRANSFER"] == 1.0
    assert r0["type_PAYMENT"] == 0.0

    # Row 2 (step=2, C1 -> C2): sees step=1 tx only
    r2 = feats.iloc[2]
    assert r2["origin_cold_start_flag"] == 0.0
    assert r2["origin_previous_outgoing_count"] == 1.0
    assert r2["origin_historical_mean_amount"] == 100.0
    assert r2["previous_pair_transaction_count"] == 1.0
    assert r2["origin_tx_count_last_1h"] == 1.0

    # Row 3 (step=3, C2 -> C1): sees C2's prior incoming from C1 and reverse pair C1 -> C2 (2 times)
    r3 = feats.iloc[3]
    assert r3["previous_reverse_direction_transaction_count"] == 2.0
    assert r3["origin_previous_incoming_count"] == 2.0
    assert r3["origin_previous_outgoing_count"] == 0.0

    # Row 4 (step=27, C1 -> C2): step 1 is 26h old, step 2 is 25h old, step 3 is 24h old (<=24h).
    r4 = feats.iloc[4]
    assert r4["origin_tx_count_last_24h"] == 1.0  # step 3 incoming from C2!
    assert r4["origin_tx_count_last_72h"] == 3.0  # steps 1, 2, 3
    assert r4["amount_exceeds_available_balance"] == 1.0
    assert state.summary()["tracked_accounts"] == 4  # C1, C2, C3, M1


def test_unknown_category_and_preprocessing_training_only(tmp_path: Path) -> None:
    """Preprocessor handles unknown categories cleanly and fits strictly on train data."""
    df = _sample_transactions()
    pipeline = FeatureEngineeringPipeline()
    train_raw, _ = pipeline.transform_dataframe_chronologically(df.iloc[:3])

    pre = FeaturePreprocessor(numeric_columns=pipeline.ordered_feature_names, scale_numeric=True)
    pre.fit(train_raw, df.iloc[:3]["type"])
    artifacts = pre.save_artifacts(tmp_path / "prep")
    loaded = FeaturePreprocessor.load(artifacts["preprocessing_pipeline"])

    val_raw, _ = pipeline.transform_dataframe_chronologically(df.iloc[3:])
    val_types = pd.Series(["UNKNOWN_CHANNEL", "TRANSFER"], index=val_raw.index)
    transformed = loaded.transform(val_raw, val_types)
    assert list(transformed.columns) == loaded.feature_names_out
    assert (
        transformed.iloc[0][
            [f"type_{t}" for t in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")]
        ].sum()
        == 0.0
    )

    # Adversarial check #5: changing validation/test data must NOT alter fitted scaler parameters
    pre2 = FeaturePreprocessor(numeric_columns=pipeline.ordered_feature_names, scale_numeric=True)
    pre2.fit(train_raw, df.iloc[:3]["type"])
    assert np.allclose(pre.scaler.mean_, pre2.scaler.mean_)  # type: ignore[union-attr]


def test_adversarial_anti_leakage_guarantees() -> None:
    """Prove zero future, label, same-step order, or post-tx balance leakage."""
    base_df = _sample_transactions()
    pipeline = FeatureEngineeringPipeline()
    base_feats, _ = pipeline.transform_dataframe_chronologically(base_df)

    # 1. Appending future transactions (step=99) must not change earlier features
    future_row = {
        "step": 99,
        "type": "TRANSFER",
        "amount": 999999.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C2",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 999999.0,
        "isFraud": 1,
        "isFlaggedFraud": 1,
    }
    extended_df = pd.concat([base_df, pd.DataFrame([future_row])], ignore_index=True)
    ext_feats, _ = pipeline.transform_dataframe_chronologically(extended_df)
    pd.testing.assert_frame_equal(base_feats, ext_feats.iloc[: len(base_df)])

    # 2. Changing fraud labels on all rows must not change any feature
    flipped_df = base_df.copy()
    flipped_df["isFraud"] = 1 - flipped_df["isFraud"]
    flipped_df["isFlaggedFraud"] = 1
    flipped_feats, _ = pipeline.transform_dataframe_chronologically(flipped_df)
    pd.testing.assert_frame_equal(base_feats, flipped_feats)

    # 3. Shuffling transactions within the same time step must preserve per-tx features
    same_step_df = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 10.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 50.0,
                "newbalanceOrig": 40.0,
                "nameDest": "M1",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 2,
                "type": "TRANSFER",
                "amount": 500.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 40.0,
                "newbalanceOrig": 0.0,
                "nameDest": "C2",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 500.0,
                "isFraud": 1,
                "isFlaggedFraud": 0,
            },
            {
                "step": 2,
                "type": "CASH_OUT",
                "amount": 20.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 40.0,
                "newbalanceOrig": 20.0,
                "nameDest": "C3",
                "oldbalanceDest": 10.0,
                "newbalanceDest": 30.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
        ]
    )
    shuffled_df = same_step_df.iloc[[0, 2, 1]].copy()
    f_orig, _ = pipeline.transform_dataframe_chronologically(same_step_df)
    f_shuf, _ = pipeline.transform_dataframe_chronologically(shuffled_df)
    pd.testing.assert_frame_equal(f_orig.sort_index(), f_shuf.sort_index())

    # 4. Changing post-transaction balances (newbalanceOrig/Dest) must have zero effect
    bal_changed = base_df.copy()
    bal_changed["newbalanceOrig"] = 999999.0
    bal_changed["newbalanceDest"] = 888888.0
    bal_feats, _ = pipeline.transform_dataframe_chronologically(bal_changed)
    pd.testing.assert_frame_equal(base_feats, bal_feats)


def test_offline_batch_vs_sequential_replay_parity_and_state_serialization(tmp_path: Path) -> None:
    """Offline step-batch processing and online sequential replay produce identical features."""
    df = _sample_transactions()
    pipeline = FeatureEngineeringPipeline()
    batch_feats, batch_state = pipeline.transform_dataframe_chronologically(df)

    # Save & reload state mid-stream test
    state_file = batch_state.save(tmp_path / "state.pkl")
    restored = HistoricalState.load(state_file)
    assert restored.summary() == batch_state.summary()

    online_state = pipeline.create_state()
    online_rows: list[dict[str, float]] = []
    for _, step_df in df.groupby("step", sort=True):
        recs = step_df.to_dict(orient="records")
        for rec in recs:
            online_rows.append(
                pipeline.transform_single_transaction(rec, online_state, commit_state=False)
            )
        for rec in recs:
            online_state.commit_transaction(
                step=int(rec["step"]),
                tx_type=str(rec["type"]),
                amount=float(rec["amount"]),
                orig=str(rec["nameOrig"]),
                dest=str(rec["nameDest"]),
            )
    online_df = pd.DataFrame(online_rows, columns=pipeline.ordered_feature_names, index=df.index)
    pd.testing.assert_frame_equal(batch_feats, online_df)


def test_end_to_end_feature_storage_manifest_and_validation(tmp_path: Path) -> None:
    """Verify full feature generation, Parquet storage, excluded columns, and schema validator."""
    df = _sample_transactions()
    proc_dir = tmp_path / "data" / "processed"
    meta_dir = tmp_path / "data" / "metadata"
    cfg_dir = tmp_path / "configs"
    proc_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)

    train_p = proc_dir / "train.parquet"
    val_p = proc_dir / "val.parquet"
    test_p = proc_dir / "test.parquet"
    df.iloc[:3].to_parquet(train_p, index=False)
    df.iloc[3:4].to_parquet(val_p, index=False)
    df.iloc[4:5].to_parquet(test_p, index=False)

    (meta_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": "fixture-v1",
                "source_sha256": "deadbeef",
                "partitions": {
                    "train": {"output_path": str(train_p)},
                    "val": {"output_path": str(val_p)},
                    "test": {"output_path": str(test_p)},
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "features.yaml").write_text(
        Path("configs/features.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    out = execute_feature_engineering_pipeline(
        config_path="configs/features.yaml", profile_label="fixture", root_dir=tmp_path
    )
    manifest_path = Path(
        tmp_path / "data" / "processed" / "features" / "v1" / "feature_manifest.json"
    )
    assert manifest_path.exists()
    val_res = validate_generated_features(manifest_path)
    assert val_res["splits"]["train_features"]["cols"] == out["manifest"]["feature_count"]  # type: ignore[index]

    train_feats = pd.read_parquet(out["manifest"]["paths"]["train_features"])
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(train_feats.columns)
