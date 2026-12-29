"""Causal historical account profile features for origin and destination accounts."""

from __future__ import annotations

from ml.features.base_features import safe_divide
from ml.features.historical_state import AccountHistory


def extract_account_features(
    *,
    step: int,
    tx_type: str,
    amount: float,
    orig_hist: AccountHistory | None,
    dest_hist: AccountHistory | None,
) -> dict[str, float]:
    """Compute lifetime historical statistics strictly prior to `step` for origin & destination."""
    # Origin features
    if orig_hist is None or orig_hist.total_tx_count == 0:
        orig_feats = {
            "origin_previous_transaction_count": 0.0,
            "origin_previous_outgoing_count": 0.0,
            "origin_previous_incoming_count": 0.0,
            "origin_historical_total_sent": 0.0,
            "origin_historical_total_received": 0.0,
            "origin_historical_mean_amount": 0.0,
            "origin_historical_max_amount": 0.0,
            "origin_historical_amount_std": 0.0,
            "origin_unique_counterparty_count": 0.0,
            "origin_time_since_last_transaction": -1.0,
            "origin_previous_same_type_count": 0.0,
            "origin_cold_start_flag": 1.0,
            "origin_amount_relative_to_historical_mean": 1.0,
            "origin_amount_relative_to_historical_max": 0.0,
        }
    else:
        has_out = orig_hist.out_count > 0
        mean_amt = orig_hist.out_mean if has_out else orig_hist.in_mean
        max_amt = orig_hist.max_out_amount if has_out else orig_hist.max_in_amount
        std_amt = orig_hist.out_std if has_out else orig_hist.in_std
        time_since = float(step - orig_hist.last_tx_step) if orig_hist.last_tx_step >= 0 else -1.0
        orig_feats = {
            "origin_previous_transaction_count": float(orig_hist.total_tx_count),
            "origin_previous_outgoing_count": float(orig_hist.out_count),
            "origin_previous_incoming_count": float(orig_hist.in_count),
            "origin_historical_total_sent": orig_hist.total_sent,
            "origin_historical_total_received": orig_hist.total_received,
            "origin_historical_mean_amount": mean_amt,
            "origin_historical_max_amount": max_amt,
            "origin_historical_amount_std": std_amt,
            "origin_unique_counterparty_count": float(len(orig_hist.counterparties)),
            "origin_time_since_last_transaction": time_since,
            "origin_previous_same_type_count": float(orig_hist.type_counts.get(tx_type, 0)),
            "origin_cold_start_flag": 0.0,
            "origin_amount_relative_to_historical_mean": (
                safe_divide(amount, mean_amt, 1.0) if mean_amt > 0.0 else 1.0
            ),
            "origin_amount_relative_to_historical_max": (
                safe_divide(amount, max_amt, 0.0) if max_amt > 0.0 else 0.0
            ),
        }

    # Destination features (crucial in PaySim where originators rarely repeat but destinations do)
    if dest_hist is None or dest_hist.total_tx_count == 0:
        dest_feats = {
            "destination_previous_transaction_count": 0.0,
            "destination_previous_incoming_count": 0.0,
            "destination_previous_outgoing_count": 0.0,
            "destination_historical_total_received": 0.0,
            "destination_historical_total_sent": 0.0,
            "destination_historical_mean_amount": 0.0,
            "destination_historical_max_amount": 0.0,
            "destination_historical_amount_std": 0.0,
            "destination_unique_counterparty_count": 0.0,
            "destination_time_since_last_transaction": -1.0,
            "destination_cold_start_flag": 1.0,
        }
    else:
        has_in = dest_hist.in_count > 0
        d_mean = dest_hist.in_mean if has_in else dest_hist.out_mean
        d_max = dest_hist.max_in_amount if has_in else dest_hist.max_out_amount
        d_std = dest_hist.in_std if has_in else dest_hist.out_std
        d_since = float(step - dest_hist.last_tx_step) if dest_hist.last_tx_step >= 0 else -1.0
        dest_feats = {
            "destination_previous_transaction_count": float(dest_hist.total_tx_count),
            "destination_previous_incoming_count": float(dest_hist.in_count),
            "destination_previous_outgoing_count": float(dest_hist.out_count),
            "destination_historical_total_received": dest_hist.total_received,
            "destination_historical_total_sent": dest_hist.total_sent,
            "destination_historical_mean_amount": d_mean,
            "destination_historical_max_amount": d_max,
            "destination_historical_amount_std": d_std,
            "destination_unique_counterparty_count": float(len(dest_hist.counterparties)),
            "destination_time_since_last_transaction": d_since,
            "destination_cold_start_flag": 0.0,
        }

    return {**orig_feats, **dest_feats}
