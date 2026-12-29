"""Evidence-based behavioral indicator generator grounded in actual pre-tx features."""

from __future__ import annotations

from collections.abc import Mapping


def generate_behavioral_indicators(
    feature_row: Mapping[str, float],
    *,
    max_indicators: int = 5,
) -> list[str]:
    """Extract factual behavioral anomaly indicators from observed pre-transaction features.

    These statements summarize observed feature deviations only; they are NOT causal
    explanations (reserved for SHAP in Module 8) and NOT proof of fraud.
    """
    indicators: list[str] = []

    amt = float(feature_row.get("transaction_amount", 0.0))
    orig_z = float(feature_row.get("origin_transaction_amount_zscore", 0.0))
    orig_ratio = float(feature_row.get("origin_amount_to_historical_mean_ratio", 0.0))
    above_max = float(feature_row.get("origin_amount_above_historical_max", 0.0))
    amt_bal_ratio = float(feature_row.get("amount_to_origin_balance_ratio", 0.0))
    exceeds_bal = float(feature_row.get("amount_exceeds_available_balance", 0.0))
    tx_1h = float(feature_row.get("origin_tx_count_last_1h", 0.0))
    tx_24h = float(feature_row.get("origin_tx_count_last_24h", 0.0))
    vel_ratio = float(feature_row.get("origin_short_to_long_activity_ratio", 0.0))
    first_cp = float(feature_row.get("first_time_counterparty_indicator", 0.0))
    unusual_type = float(feature_row.get("origin_unusual_transaction_type_flag", 0.0))
    orig_cold = float(feature_row.get("origin_cold_start_flag", 0.0))
    dest_cold = float(feature_row.get("destination_cold_start_flag", 0.0))

    if amt >= 200_000.0:
        indicators.append(f"High nominal transaction amount observed ({amt:,.2f}).")
    if orig_z >= 2.5:
        indicators.append(
            f"Transaction amount deviates +{orig_z:.2f} standard deviations above origin history."
        )
    elif orig_ratio >= 2.5:
        indicators.append(f"Transaction amount is {orig_ratio:.2f}x the account's historical mean.")
    if above_max > 0.5:
        indicators.append("Transaction amount exceeds account's prior maximum.")
    if amt_bal_ratio >= 0.95 and amt > 0.0:
        indicators.append(
            "Transaction uses a high share of pre-transaction origin balance "
            f"(ratio {amt_bal_ratio:.2f})."
        )
    if exceeds_bal > 0.5:
        indicators.append("Requested amount exceeds reported pre-transaction origin balance.")
    if tx_1h >= 3.0 or vel_ratio >= 0.5:
        indicators.append(
            f"Elevated short-term velocity observed "
            f"(1h count={int(tx_1h)}, 24h count={int(tx_24h)})."
        )
    if first_cp > 0.5 and orig_cold < 0.5:
        indicators.append("Transaction targets a previously unseen destination counterparty.")
    if unusual_type > 0.5 and orig_cold < 0.5:
        indicators.append("Transaction type differs from account's historical transaction mix.")
    if orig_cold > 0.5 and dest_cold > 0.5:
        indicators.append("Both origin and destination accounts are cold-start entities.")

    if not indicators:
        indicators.append(
            "No extreme threshold breaches observed across primary behavioral ratios."
        )

    return indicators[:max_indicators]
