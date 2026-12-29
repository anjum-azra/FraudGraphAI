"""Amount transformations and pre-authorization hypothetical balance ratios."""

from __future__ import annotations

import math

from ml.features.base_features import clean_non_negative_float, safe_divide


def extract_amount_features(
    *,
    amount: float,
    tx_type: str,
    oldbalance_orig: float,
    oldbalance_dest: float,
) -> dict[str, float]:
    """Compute log amount, balance ratios, and pre-authorization hypothetical balance features."""
    amt = clean_non_negative_float(amount, 0.0)
    orig_bal = clean_non_negative_float(oldbalance_orig, 0.0)
    dest_bal = clean_non_negative_float(oldbalance_dest, 0.0)

    is_cash_in = str(tx_type) == "CASH_IN"
    hypothetical_orig_after = orig_bal + amt if is_cash_in else max(orig_bal - amt, 0.0)
    exceeds_bal = 1.0 if (not is_cash_in and amt > orig_bal) else 0.0

    return {
        "log_transaction_amount": math.log1p(amt),
        "amount_to_origin_balance_ratio": min(safe_divide(amt, orig_bal + 1.0, 0.0), 1e6),
        "amount_to_destination_balance_ratio": min(safe_divide(amt, dest_bal + 1.0, 0.0), 1e6),
        "origin_balance_after_hypothetical_transfer": hypothetical_orig_after,
        "amount_exceeds_available_balance": exceeds_bal,
    }
