"""Rolling-window aggregations over strictly prior steps (t - w <= step < t)."""

from __future__ import annotations

from collections.abc import Iterable

from ml.features.base_features import safe_divide
from ml.features.historical_state import AccountHistory, RollingWindowEvent


def _aggregate_events(
    events: Iterable[RollingWindowEvent],
    *,
    current_step: int,
    windows: tuple[int, ...],
) -> dict[int, tuple[int, float, int]]:
    """Compute (count, sum_amount, unique_counterparties) for each window in a single scan."""
    counts = {w: 0 for w in windows}
    sums = {w: 0.0 for w in windows}
    cps: dict[int, set[str]] = {w: set() for w in windows}
    max_w = max(windows)

    for ev in events:
        delta = current_step - ev.step
        if delta <= 0 or delta > max_w:
            continue
        for w in windows:
            if delta <= w:
                counts[w] += 1
                sums[w] += ev.amount
                cps[w].add(ev.counterparty)

    return {w: (counts[w], sums[w], len(cps[w])) for w in windows}


def extract_rolling_features(
    *,
    step: int,
    orig_hist: AccountHistory | None,
    dest_hist: AccountHistory | None,
    windows: tuple[int, ...] = (1, 6, 24, 72),
) -> dict[str, float]:
    """Compute rolling-window count, sum, average, and unique counterparty features."""
    orig_out_agg = (
        _aggregate_events(orig_hist.out_window, current_step=step, windows=windows)
        if orig_hist is not None
        else {w: (0, 0.0, 0) for w in windows}
    )
    orig_in_agg = (
        _aggregate_events(orig_hist.in_window, current_step=step, windows=windows)
        if orig_hist is not None
        else {w: (0, 0.0, 0) for w in windows}
    )
    dest_in_agg = (
        _aggregate_events(dest_hist.in_window, current_step=step, windows=windows)
        if dest_hist is not None
        else {w: (0, 0.0, 0) for w in windows}
    )
    dest_out_agg = (
        _aggregate_events(dest_hist.out_window, current_step=step, windows=windows)
        if dest_hist is not None
        else {w: (0, 0.0, 0) for w in windows}
    )

    feats: dict[str, float] = {}
    for w in windows:
        o_out_c, o_out_sum, o_out_u = orig_out_agg[w]
        o_in_c, o_in_sum, _ = orig_in_agg[w]
        d_in_c, d_in_sum, d_in_u = dest_in_agg[w]
        d_out_c, d_out_sum, _ = dest_out_agg[w]

        feats[f"origin_tx_count_last_{w}h"] = float(o_out_c + o_in_c)
        feats[f"origin_amount_sent_last_{w}h"] = o_out_sum
        feats[f"origin_amount_received_last_{w}h"] = o_in_sum
        feats[f"origin_mean_amount_last_{w}h"] = safe_divide(o_out_sum, float(o_out_c), 0.0)
        feats[f"origin_unique_recipients_last_{w}h"] = float(o_out_u)

        feats[f"destination_tx_count_last_{w}h"] = float(d_in_c + d_out_c)
        feats[f"destination_amount_received_last_{w}h"] = d_in_sum
        feats[f"destination_amount_sent_last_{w}h"] = d_out_sum
        feats[f"destination_mean_amount_last_{w}h"] = safe_divide(d_in_sum, float(d_in_c), 0.0)
        feats[f"destination_unique_senders_last_{w}h"] = float(d_in_u)

    return feats
