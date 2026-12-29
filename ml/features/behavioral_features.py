"""Behavioral deviation features comparing current transaction to causal account baseline."""

from __future__ import annotations

from ml.features.base_features import clean_non_negative_float, safe_divide
from ml.features.historical_state import AccountHistory


def extract_behavioral_features(
    *,
    tx_type: str,
    amount: float,
    orig_id: str,
    dest_id: str,
    orig_hist: AccountHistory | None,
    dest_hist: AccountHistory | None,
    rolling_feats: dict[str, float],
    min_history_for_zscore: int = 3,
) -> dict[str, float]:
    """Measure deviations from account historical behavior with min-history & zero-std guards."""
    amt = clean_non_negative_float(amount, 0.0)

    # Origin behavioral deviations
    if orig_hist is None or orig_hist.out_count == 0:
        orig_mean_ratio = 1.0
        orig_zscore = 0.0
        orig_above_max = 0.0
        orig_unusual_type = 0.0
        orig_insufficient_hist = 1.0
        first_time_cp = 1.0
    else:
        orig_mean_ratio = safe_divide(amt, orig_hist.out_mean + 1.0, 1.0)
        orig_above_max = 1.0 if amt > orig_hist.max_out_amount else 0.0
        orig_unusual_type = 1.0 if orig_hist.type_counts.get(tx_type, 0) == 0 else 0.0
        first_time_cp = 0.0 if dest_id in orig_hist.counterparties else 1.0
        if orig_hist.out_count >= min_history_for_zscore and orig_hist.out_std > 1e-6:
            orig_zscore = max(-50.0, min(50.0, (amt - orig_hist.out_mean) / orig_hist.out_std))
            orig_insufficient_hist = 0.0
        else:
            orig_zscore = 0.0
            orig_insufficient_hist = 1.0

    # Destination behavioral deviations
    if dest_hist is None or dest_hist.in_count == 0:
        dest_mean_ratio = 1.0
        dest_zscore = 0.0
        dest_above_max = 0.0
        dest_insufficient_hist = 1.0
    else:
        dest_mean_ratio = safe_divide(amt, dest_hist.in_mean + 1.0, 1.0)
        dest_above_max = 1.0 if amt > dest_hist.max_in_amount else 0.0
        if dest_hist.in_count >= min_history_for_zscore and dest_hist.in_std > 1e-6:
            dest_zscore = max(-50.0, min(50.0, (amt - dest_hist.in_mean) / dest_hist.in_std))
            dest_insufficient_hist = 0.0
        else:
            dest_zscore = 0.0
            dest_insufficient_hist = 1.0

    # Destination activity spike vs 72h average hourly rate
    dest_1h = rolling_feats.get("destination_tx_count_last_1h", 0.0)
    dest_72h = rolling_feats.get("destination_tx_count_last_72h", 0.0)
    dest_activity_dev = safe_divide(dest_1h - (dest_72h / 72.0), (dest_72h / 72.0) + 1.0, 0.0)
    _ = orig_id  # explicit signature symmetry

    return {
        "origin_amount_to_historical_mean_ratio": min(orig_mean_ratio, 1e6),
        "origin_transaction_amount_zscore": orig_zscore,
        "origin_amount_above_historical_max": orig_above_max,
        "origin_unusual_transaction_type_flag": orig_unusual_type,
        "origin_insufficient_history_flag": orig_insufficient_hist,
        "first_time_counterparty_indicator": first_time_cp,
        "destination_amount_to_historical_mean_ratio": min(dest_mean_ratio, 1e6),
        "destination_transaction_amount_zscore": dest_zscore,
        "destination_amount_above_historical_max": dest_above_max,
        "destination_insufficient_history_flag": dest_insufficient_hist,
        "destination_activity_deviation": dest_activity_dev,
    }
