"""Lightweight historical counterparty relationship features (no advanced graph algorithms)."""

from __future__ import annotations

from ml.features.base_features import safe_divide
from ml.features.historical_state import AccountHistory, PairHistory


def extract_relationship_features(
    *,
    step: int,
    pair_hist: PairHistory | None,
    reverse_pair_hist: PairHistory | None,
    orig_hist: AccountHistory | None,
    dest_hist: AccountHistory | None,
) -> dict[str, float]:
    """Compute causal pairwise interaction counts, amounts, recency, and diversity."""
    if pair_hist is None or pair_hist.tx_count == 0:
        prev_cnt = 0.0
        prev_amt = 0.0
        prev_mean = 0.0
        time_since = -1.0
        first_time = 1.0
    else:
        prev_cnt = float(pair_hist.tx_count)
        prev_amt = pair_hist.total_amount
        prev_mean = pair_hist.mean_amount
        time_since = float(step - pair_hist.last_step) if pair_hist.last_step >= 0 else -1.0
        first_time = 0.0

    rev_cnt = float(reverse_pair_hist.tx_count) if reverse_pair_hist is not None else 0.0

    orig_div = (
        safe_divide(float(len(orig_hist.counterparties)), float(orig_hist.total_tx_count), 0.0)
        if orig_hist is not None and orig_hist.total_tx_count > 0
        else 0.0
    )
    dest_div = (
        safe_divide(float(len(dest_hist.counterparties)), float(dest_hist.total_tx_count), 0.0)
        if dest_hist is not None and dest_hist.total_tx_count > 0
        else 0.0
    )

    return {
        "previous_pair_transaction_count": prev_cnt,
        "previous_pair_total_amount": prev_amt,
        "previous_pair_mean_amount": prev_mean,
        "time_since_previous_pair_transaction": time_since,
        "first_time_relationship_indicator": first_time,
        "previous_reverse_direction_transaction_count": rev_cnt,
        "origin_counterparty_diversity": orig_div,
        "destination_sender_diversity": dest_div,
    }
