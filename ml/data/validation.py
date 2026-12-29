"""Automated data validation and quality reporting for PaySim datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.schema import (
    PAYSIM_COLUMNS,
    PAYSIM_NUMERIC_COLUMNS,
    PAYSIM_TRANSACTION_TYPES,
)

ACCOUNT_ID_PATTERN = re.compile(r"^[CM]\d+$")


def validate_paysim_dataframe(
    df: pd.DataFrame,
    *,
    dataset_label: str = "paysim",
    balance_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Run comprehensive quality checks distinguishing invalid data from simulator behavior."""
    total_rows = int(len(df))
    columns = [str(c) for c in df.columns]
    missing_columns = [c for c in PAYSIM_COLUMNS if c not in columns]
    unexpected_columns = [c for c in columns if c not in PAYSIM_COLUMNS]

    missing_values: dict[str, int] = {
        col: int(df[col].isna().sum()) for col in columns if int(df[col].isna().sum()) > 0
    }

    infinite_values: dict[str, int] = {}
    for col in PAYSIM_NUMERIC_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            inf_count = int(np.isinf(df[col].to_numpy(dtype="float64", copy=False)).sum())
            if inf_count > 0:
                infinite_values[col] = inf_count

    invalid_dtypes: list[dict[str, str]] = []
    for col in PAYSIM_NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            invalid_dtypes.append({"column": col, "actual_dtype": str(df[col].dtype)})

    invalid_types_count = 0
    invalid_type_values: list[str] = []
    if "type" in df.columns:
        valid_mask = df["type"].astype("string").isin(PAYSIM_TRANSACTION_TYPES)
        invalid_types_count = int((~valid_mask).sum())
        if invalid_types_count > 0:
            invalid_type_values = [
                str(v) for v in df.loc[~valid_mask, "type"].dropna().unique().tolist()[:10]
            ]

    negative_amount_count = 0
    zero_amount_count = 0
    if "amount" in df.columns and pd.api.types.is_numeric_dtype(df["amount"]):
        negative_amount_count = int((df["amount"] < 0).sum())
        zero_amount_count = int((df["amount"] == 0).sum())

    negative_balance_counts: dict[str, int] = {}
    for bcol in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        if bcol in df.columns and pd.api.types.is_numeric_dtype(df[bcol]):
            neg_cnt = int((df[bcol] < 0).sum())
            if neg_cnt > 0:
                negative_balance_counts[bcol] = neg_cnt

    invalid_step_count = 0
    if "step" in df.columns and pd.api.types.is_numeric_dtype(df["step"]):
        invalid_step_count = int((df["step"] < 1).sum())

    invalid_label_counts: dict[str, int] = {}
    for lcol in ("isFraud", "isFlaggedFraud"):
        if lcol in df.columns and pd.api.types.is_numeric_dtype(df[lcol]):
            bad_lbl = int((~df[lcol].isin([0, 1])).sum())
            if bad_lbl > 0:
                invalid_label_counts[lcol] = bad_lbl

    invalid_account_ids: dict[str, int] = {}
    for acol in ("nameOrig", "nameDest"):
        if acol in df.columns:
            series = df[acol].astype("string").fillna("")
            bad_acc = int((~series.str.match(ACCOUNT_ID_PATTERN)).sum())
            if bad_acc > 0:
                invalid_account_ids[acol] = bad_acc

    exact_duplicate_count = int(df.duplicated().sum())

    # Simulator-specific balance accounting inconsistencies (NOT invalid records!)
    orig_balance_inconsistency = 0
    dest_balance_inconsistency = 0
    merchant_dest_zero_balance_count = 0
    if all(
        c in df.columns and pd.api.types.is_numeric_dtype(df[c])
        for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
    ):
        orig_expected_out = df["oldbalanceOrg"] - df["amount"]
        orig_expected_in = df["oldbalanceOrg"] + df["amount"]
        is_cash_in = df["type"].astype("string") == "CASH_IN"
        orig_diff = np.where(
            is_cash_in,
            np.abs(df["newbalanceOrig"] - orig_expected_in),
            np.abs(df["newbalanceOrig"] - orig_expected_out),
        )
        orig_balance_inconsistency = int((orig_diff > balance_tolerance).sum())

        dest_expected = np.where(
            is_cash_in,
            df["oldbalanceDest"] - df["amount"],
            df["oldbalanceDest"] + df["amount"],
        )
        dest_diff = np.abs(df["newbalanceDest"] - dest_expected)
        dest_balance_inconsistency = int((dest_diff > balance_tolerance).sum())

    if "nameDest" in df.columns and "oldbalanceDest" in df.columns:
        is_merchant_dest = df["nameDest"].astype("string").str.startswith("M").fillna(False)
        merchant_dest_zero_balance_count = int(
            (is_merchant_dest & (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)).sum()
        )

    # Potential fraud indicators (valid domain events, NEVER removed!)
    high_risk_type_count = (
        int(df["type"].astype("string").isin(["TRANSFER", "CASH_OUT"]).sum())
        if "type" in df.columns
        else 0
    )
    drain_to_zero_count = (
        int(
            (
                (df["oldbalanceOrg"] > 0)
                & (df["newbalanceOrig"] == 0)
                & (df["amount"] >= df["oldbalanceOrg"] - balance_tolerance)
            ).sum()
        )
        if all(c in df.columns for c in ("oldbalanceOrg", "newbalanceOrig", "amount"))
        else 0
    )

    hard_errors = (
        len(missing_columns)
        + sum(missing_values.values())
        + sum(infinite_values.values())
        + len(invalid_dtypes)
        + invalid_types_count
        + negative_amount_count
        + sum(negative_balance_counts.values())
        + invalid_step_count
        + sum(invalid_label_counts.values())
        + sum(invalid_account_ids.values())
    )

    def _pct(count: int) -> float:
        return round((count / total_rows) * 100.0, 4) if total_rows > 0 else 0.0

    return {
        "dataset_label": dataset_label,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "validation_passed": hard_errors == 0,
        "hard_error_count": hard_errors,
        "invalid_data": {
            "missing_columns": missing_columns,
            "unexpected_columns": unexpected_columns,
            "invalid_dtypes": invalid_dtypes,
            "missing_values": missing_values,
            "infinite_values": infinite_values,
            "invalid_transaction_type_count": invalid_types_count,
            "invalid_transaction_type_samples": invalid_type_values,
            "negative_amount_count": negative_amount_count,
            "negative_balance_counts": negative_balance_counts,
            "invalid_step_count": invalid_step_count,
            "invalid_label_counts": invalid_label_counts,
            "invalid_account_id_counts": invalid_account_ids,
        },
        "valid_unusual_data": {
            "exact_duplicate_rows": exact_duplicate_count,
            "exact_duplicate_pct": _pct(exact_duplicate_count),
            "zero_amount_rows": zero_amount_count,
            "zero_amount_pct": _pct(zero_amount_count),
        },
        "potential_fraud_indicators": {
            "transfer_or_cash_out_rows": high_risk_type_count,
            "transfer_or_cash_out_pct": _pct(high_risk_type_count),
            "full_origin_balance_drain_rows": drain_to_zero_count,
            "full_origin_balance_drain_pct": _pct(drain_to_zero_count),
        },
        "simulator_behavior": {
            "origin_balance_math_mismatch_rows": orig_balance_inconsistency,
            "origin_balance_math_mismatch_pct": _pct(orig_balance_inconsistency),
            "dest_balance_math_mismatch_rows": dest_balance_inconsistency,
            "dest_balance_math_mismatch_pct": _pct(dest_balance_inconsistency),
            "merchant_dest_zero_balance_rows": merchant_dest_zero_balance_count,
            "merchant_dest_zero_balance_pct": _pct(merchant_dest_zero_balance_count),
            "note": (
                "PaySim frequently records 0.0 balances for 'M*' merchant destinations and "
                "exhibits balance-equation mismatches on simulated drains/cancels. "
                "These rows are preserved intact rather than removed."
            ),
        },
    }


def save_quality_reports(
    report: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown quality reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "quality_report.json"
    md_path = out / "quality_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    inv = report["invalid_data"]
    unusual = report["valid_unusual_data"]
    ind = report["potential_fraud_indicators"]
    sim = report["simulator_behavior"]

    lines = [
        f"# Data Quality Report — {report['dataset_label']}",
        "",
        f"- **Total Rows Checked:** {report['total_rows']:,}",
        f"- **Total Columns:** {report['total_columns']}",
        (
            f"- **Validation Passed (Zero Hard Errors):** `{report['validation_passed']}` "
            f"({report['hard_error_count']} hard errors)"
        ),
        "",
        "## 1. Invalid Data Checks",
        f"- Missing columns: `{inv['missing_columns']}`",
        f"- Unexpected columns: `{inv['unexpected_columns']}`",
        f"- Invalid dtypes: `{inv['invalid_dtypes']}`",
        f"- Missing values: `{inv['missing_values']}`",
        f"- Infinite values: `{inv['infinite_values']}`",
        f"- Invalid transaction types: {inv['invalid_transaction_type_count']:,}",
        f"- Negative amounts: {inv['negative_amount_count']:,}",
        f"- Negative balances: `{inv['negative_balance_counts']}`",
        f"- Invalid step (< 1): {inv['invalid_step_count']:,}",
        f"- Invalid labels (not 0/1): `{inv['invalid_label_counts']}`",
        f"- Invalid account IDs: `{inv['invalid_account_id_counts']}`",
        "",
        "## 2. Valid Unusual Data",
        (
            f"- Exact duplicate rows: {unusual['exact_duplicate_rows']:,} "
            f"({unusual['exact_duplicate_pct']}%)"
        ),
        f"- Zero-amount rows: {unusual['zero_amount_rows']:,} ({unusual['zero_amount_pct']}%)",
        "",
        "## 3. Potential Fraud Indicators (Preserved Intact)",
        (
            f"- TRANSFER / CASH_OUT rows: {ind['transfer_or_cash_out_rows']:,} "
            f"({ind['transfer_or_cash_out_pct']}%)"
        ),
        (
            f"- Full origin balance drain rows: {ind['full_origin_balance_drain_rows']:,} "
            f"({ind['full_origin_balance_drain_pct']}%)"
        ),
        "",
        "## 4. Simulator-Specific Behavior (Preserved Intact)",
        (
            f"- Origin balance math mismatches: "
            f"{sim['origin_balance_math_mismatch_rows']:,} "
            f"({sim['origin_balance_math_mismatch_pct']}%)"
        ),
        (
            f"- Destination balance math mismatches: "
            f"{sim['dest_balance_math_mismatch_rows']:,} "
            f"({sim['dest_balance_math_mismatch_pct']}%)"
        ),
        (
            f"- Merchant destination zero balances (`M*`): "
            f"{sim['merchant_dest_zero_balance_rows']:,} "
            f"({sim['merchant_dest_zero_balance_pct']}%)"
        ),
        "",
        f"> {sim['note']}",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
