"""Deterministic unit and integration tests for Module 2 data, EDA, splitting, and graphs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.analysis.eda import compute_eda_summary, run_full_eda
from ml.analysis.graph_exploration import build_transaction_multidigraph
from ml.data.ingestion import DatasetNotFoundError, SchemaValidationError, ingest_paysim_csv
from ml.data.preprocessing import preprocess_paysim_dataframe
from ml.data.schema import PAYSIM_COLUMNS, get_feature_manifest
from ml.data.splitting import split_chronologically_by_step
from ml.data.validation import save_quality_reports, validate_paysim_dataframe
from scripts.run_module2_pipeline import run_module2_pipeline


def _build_fixture_df() -> pd.DataFrame:
    """Create a small deterministic synthetic test fixture (NOT actual PaySim data)."""
    rows = []
    # 10 steps, 6 rows per step (60 rows total), with repeated edges and 6 fraud rows
    for step in range(1, 11):
        rows.append(
            {
                "step": step,
                "type": "PAYMENT",
                "amount": 100.0 + step,
                "nameOrig": f"C100{step}",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 5000.0 - (100.0 + step),
                "nameDest": "M9001",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            }
        )
        rows.append(
            {
                "step": step,
                "type": "CASH_IN",
                "amount": 250.0,
                "nameOrig": "C2001",
                "oldbalanceOrg": 1000.0,
                "newbalanceOrig": 1250.0,
                "nameDest": "C3001",
                "oldbalanceDest": 500.0,
                "newbalanceDest": 250.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            }
        )
        rows.append(
            {
                "step": step,
                "type": "DEBIT",
                "amount": 45.0,
                "nameOrig": "C2001",
                "oldbalanceOrg": 1250.0,
                "newbalanceOrig": 1205.0,
                "nameDest": "C3001",
                "oldbalanceDest": 250.0,
                "newbalanceDest": 295.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            }
        )
        # Repeat same orig->dest edge across steps for multi-edge graph test
        is_fraud_tx = 1 if step in (2, 4, 6, 8, 9, 10) else 0
        amt = 15000.0 if is_fraud_tx else 300.0
        rows.append(
            {
                "step": step,
                "type": "TRANSFER",
                "amount": amt,
                "nameOrig": "C4001",
                "oldbalanceOrg": amt,
                "newbalanceOrig": 0.0,
                "nameDest": "C5001",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0 if is_fraud_tx else amt,
                "isFraud": is_fraud_tx,
                "isFlaggedFraud": 0,
            }
        )
        rows.append(
            {
                "step": step,
                "type": "CASH_OUT",
                "amount": 800.0,
                "nameOrig": f"C600{step}",
                "oldbalanceOrg": 2000.0,
                "newbalanceOrig": 1200.0,
                "nameDest": "C7001",
                "oldbalanceDest": 100.0,
                "newbalanceDest": 900.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            }
        )
    return pd.DataFrame(rows, columns=list(PAYSIM_COLUMNS))


def test_missing_dataset_and_missing_columns_errors(tmp_path: Path) -> None:
    """Missing CSV and missing required columns raise explicit typed errors."""
    with pytest.raises(DatasetNotFoundError):
        ingest_paysim_csv(
            csv_path=tmp_path / "does_not_exist.csv",
            interim_dir=tmp_path / "interim",
            metadata_dir=tmp_path / "meta",
        )

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"step": [1], "amount": [10.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(SchemaValidationError):
        ingest_paysim_csv(
            csv_path=bad_csv,
            interim_dir=tmp_path / "interim",
            metadata_dir=tmp_path / "meta",
        )


def test_validation_detects_all_invalid_and_unusual_conditions(tmp_path: Path) -> None:
    """Quality validator catches bad types, nulls, inf, negative amounts, bad labels, duplicates."""
    df = _build_fixture_df()
    # Add an exact duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    # Inject invalid conditions on controlled rows
    df.loc[1, "type"] = "CRYPTO_SWAP"
    df.loc[2, "amount"] = -50.0
    df.loc[3, "oldbalanceOrg"] = np.inf
    df.loc[4, "isFraud"] = 9
    df.loc[5, "nameOrig"] = ""
    df.loc[6, "step"] = 0
    df.loc[7, "amount"] = np.nan

    report = validate_paysim_dataframe(df, dataset_label="Synthetic Test Fixture")
    assert report["validation_passed"] is False
    inv = report["invalid_data"]
    assert inv["invalid_transaction_type_count"] == 1
    assert inv["negative_amount_count"] == 1
    assert inv["infinite_values"]["oldbalanceOrg"] == 1
    assert inv["invalid_label_counts"]["isFraud"] == 1
    assert inv["invalid_account_id_counts"]["nameOrig"] == 1
    assert inv["invalid_step_count"] == 1
    assert inv["missing_values"]["amount"] == 1
    assert report["valid_unusual_data"]["exact_duplicate_rows"] >= 1

    json_p, md_p = save_quality_reports(report, tmp_path / "quality")
    assert json_p.exists() and md_p.exists()


def test_ingestion_lightweight_profile_preserves_complete_steps(tmp_path: Path) -> None:
    """Lightweight ingestion retains complete contiguous step groups and writes metadata."""
    df = _build_fixture_df()
    raw_csv = tmp_path / "raw_fixture.csv"
    df.to_csv(raw_csv, index=False)

    res = ingest_paysim_csv(
        csv_path=raw_csv,
        interim_dir=tmp_path / "interim",
        metadata_dir=tmp_path / "meta",
        profile="lightweight",
        chunk_size=12,
        max_rows=22,
    )
    assert res.retained_rows >= 22
    assert res.retained_rows % 5 == 0  # Every step has 5 rows, so no step was split mid-way
    assert Path(res.interim_parquet_path).exists()
    assert Path(res.metadata_path).exists()
    meta = json.loads(Path(res.metadata_path).read_text(encoding="utf-8"))
    assert meta["source_sha256"] == res.source_sha256
    assert meta["is_synthetic"] is True


def test_chronological_splitting_and_feature_exclusion_rules(tmp_path: Path) -> None:
    """Splits keep complete step groups with zero overlap; manifest excludes leakage columns."""
    df = _build_fixture_df()
    cleaned, _ = preprocess_paysim_dataframe(df)
    manifest = split_chronologically_by_step(
        cleaned,
        output_dir=tmp_path / "processed",
        metadata_dir=tmp_path / "meta",
        dataset_version="fixture-v1",
        source_sha256="abc123",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
    )
    parts = manifest["partitions"]
    assert parts["train"]["step_max"] < parts["val"]["step_min"]
    assert parts["val"]["step_max"] < parts["test"]["step_min"]
    total_split_rows = sum(parts[p]["row_count"] for p in ("train", "val", "test"))
    assert total_split_rows == len(cleaned)

    feat_manifest = get_feature_manifest()
    excluded = set(feat_manifest["excluded_columns"].keys())
    assert {
        "isFraud",
        "isFlaggedFraud",
        "newbalanceOrig",
        "newbalanceDest",
        "nameOrig",
        "nameDest",
    }.issubset(excluded)


def test_eda_calculations_graph_multiedges_and_full_pipeline(tmp_path: Path) -> None:
    """EDA computes fraud rates, MultiDiGraph preserves parallel edges, and 15 charts render."""
    df = _build_fixture_df()
    eda = compute_eda_summary(df, dataset_label="Synthetic Test Fixture")
    assert eda["overview"]["total_transactions"] == 50
    assert eda["class_imbalance"]["fraud_count"] == 6
    assert eda["class_imbalance"]["genuine_count"] == 44

    transfer_row = next(r for r in eda["transaction_types"] if r["type"] == "TRANSFER")
    assert transfer_row["transaction_count"] == 10
    assert transfer_row["fraud_count"] == 6
    assert transfer_row["within_type_fraud_rate_pct"] == 60.0

    # Parallel edge preservation: C4001 -> C5001 occurs 10 times across steps
    graph, meta = build_transaction_multidigraph(df, max_edges=1000, max_steps=10)
    assert meta["edges_loaded"] == 50
    assert graph.number_of_edges("C4001", "C5001") == 10

    full_eda = run_full_eda(
        df,
        eda_dir=tmp_path / "eda",
        figures_dir=tmp_path / "figures",
        dataset_label="Synthetic Test Fixture",
    )
    assert len(full_eda["visualizations"]) == 15
    assert all(Path(p).exists() for p in full_eda["visualizations"])

    # End-to-end pipeline script verification on isolated config
    cfg_path = tmp_path / "data.yaml"
    raw_csv = tmp_path / "raw" / "PS_20174392719_1491204439457_log.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_csv, index=False)

    cfg_text = (
        Path("configs/data.yaml")
        .read_text(encoding="utf-8")
        .replace('"data/raw"', f'"{(tmp_path / "raw").as_posix()}"')
        .replace('"data/interim"', f'"{(tmp_path / "interim").as_posix()}"')
        .replace('"data/processed"', f'"{(tmp_path / "processed").as_posix()}"')
        .replace('"data/metadata"', f'"{(tmp_path / "metadata").as_posix()}"')
        .replace('"reports"', f'"{(tmp_path / "reports").as_posix()}"')
        .replace('"reports/figures"', f'"{(tmp_path / "reports/figures").as_posix()}"')
        .replace('"reports/data_quality"', f'"{(tmp_path / "reports/data_quality").as_posix()}"')
        .replace('"reports/eda"', f'"{(tmp_path / "reports/eda").as_posix()}"')
    )
    cfg_path.write_text(cfg_text, encoding="utf-8")

    run_record = run_module2_pipeline(config_path=cfg_path, profile="lightweight")
    assert run_record["profile"] == "lightweight"
    assert (tmp_path / "metadata" / "pipeline_run_metadata.json").exists()
