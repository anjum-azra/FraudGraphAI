"""Raw eligible pre-transaction features and safe numerical helpers."""

from __future__ import annotations

import math


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two finite floats, guarding zero denominators and overflow."""
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return default
    if abs(denominator) <= 1e-12:
        return default
    res = numerator / denominator
    return res if math.isfinite(res) else default


def clean_non_negative_float(value: float, default: float = 0.0) -> float:
    """Convert missing/NaN/infinite/negative raw floats safely."""
    if value is None or not math.isfinite(value) or value < 0.0:
        return default
    return float(value)


def extract_base_features(
    *,
    amount: float,
    oldbalance_orig: float,
    oldbalance_dest: float,
    orig_id: str,
    dest_id: str,
) -> dict[str, float]:
    """Compute strictly pre-authorization transaction and balance indicator features."""
    amt = clean_non_negative_float(amount, 0.0)
    orig_bal = clean_non_negative_float(oldbalance_orig, 0.0)
    dest_bal = clean_non_negative_float(oldbalance_dest, 0.0)
    return {
        "transaction_amount": amt,
        "origin_balance_before": orig_bal,
        "destination_balance_before": dest_bal,
        "origin_is_merchant": 1.0 if str(orig_id).startswith("M") else 0.0,
        "destination_is_merchant": 1.0 if str(dest_id).startswith("M") else 0.0,
        "origin_zero_balance_flag": 1.0 if orig_bal == 0.0 else 0.0,
        "destination_zero_balance_flag": 1.0 if dest_bal == 0.0 else 0.0,
    }
