"""Transaction velocity and short-term vs long-term activity ratio features."""

from __future__ import annotations

from ml.features.base_features import safe_divide


def extract_velocity_features(
    *,
    rolling_feats: dict[str, float],
    account_feats: dict[str, float],
) -> dict[str, float]:
    """Compute velocity ratios comparing short-term bursts against longer rolling baselines."""
    orig_1h = rolling_feats.get("origin_tx_count_last_1h", 0.0)
    orig_24h = rolling_feats.get("origin_tx_count_last_24h", 0.0)
    orig_amt_1h = rolling_feats.get("origin_amount_sent_last_1h", 0.0)
    orig_amt_24h = rolling_feats.get("origin_amount_sent_last_24h", 0.0)

    dest_1h = rolling_feats.get("destination_tx_count_last_1h", 0.0)
    dest_24h = rolling_feats.get("destination_tx_count_last_24h", 0.0)
    dest_72h = rolling_feats.get("destination_tx_count_last_72h", 0.0)
    dest_amt_24h = rolling_feats.get("destination_amount_received_last_24h", 0.0)
    dest_amt_72h = rolling_feats.get("destination_amount_received_last_72h", 0.0)

    return {
        "origin_short_to_long_activity_ratio": safe_divide(
            orig_1h + 0.01, (orig_24h / 24.0) + 0.01, 1.0
        ),
        "origin_short_to_long_amount_ratio": safe_divide(
            orig_amt_1h + 1.0, (orig_amt_24h / 24.0) + 1.0, 1.0
        ),
        "destination_short_to_long_activity_ratio": safe_divide(
            dest_1h + 0.01, (dest_24h / 24.0) + 0.01, 1.0
        ),
        "destination_24h_to_72h_activity_ratio": safe_divide(
            dest_24h + 0.01, (dest_72h / 3.0) + 0.01, 1.0
        ),
        "destination_24h_to_72h_amount_ratio": safe_divide(
            dest_amt_24h + 1.0, (dest_amt_72h / 3.0) + 1.0, 1.0
        ),
        "origin_time_since_prev_tx": account_feats.get("origin_time_since_last_transaction", -1.0),
    }
