# Feature Dictionary (Version `v1` — 113 Features)

Complete machine-readable specifications (including formulas, source columns, missing-value policies, rolling windows, and leakage risk ratings) are stored in [feature_registry.json](file:///C:/Users/DELL/Desktop/FraudGraphAI/data/processed/features/v1/feature_registry.json) and served via `GET /api/v1/features/registry`.

## Category Summary (113 Total Features)

1. **Transaction (`7`):** `transaction_amount`, `origin_balance_before`, `destination_balance_before`, `origin_is_merchant`, `destination_is_merchant`, `origin_zero_balance_flag`, `destination_zero_balance_flag`.
2. **Amount (`5`):** `log_transaction_amount` ($\ln(1+\text{amount})$), `amount_to_origin_balance_ratio`, `amount_to_destination_balance_ratio`, `origin_balance_after_hypothetical_transfer` (pre-auth hypothetical calculation, NOT observed `newbalanceOrig`), `amount_exceeds_available_balance`.
3. **Categorical (`5`):** One-hot `type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER` (`handle_unknown="ignore"`).
4. **Temporal (`6`):** `simulated_step`, `elapsed_simulation_hours`, `simulated_hour_of_day` (`step % 24`), `simulated_day_index` (`(step-1)//24`), `hour_sin`, `hour_cos`. *(Assumes simulated hourly steps; never invents calendar dates/timezones.)*
5. **Account Historical (`25`):** Origin (`14`) & Destination (`11`) lifetime prior counts, totals, Welford mean/std, max, unique counterparties, recency (`-1.0` cold-start sentinel), same-type count, and explicit `*_cold_start_flag`.
6. **Rolling Windows (`40`):** For `w ∈ {1, 6, 24, 72}` simulated hours (`t - w <= step_hist < t`): origin & destination tx counts, sent/received sums, mean amounts, and unique counterparties.
7. **Velocity (`6`):** `origin_short_to_long_activity_ratio`, `origin_short_to_long_amount_ratio`, `destination_short_to_long_activity_ratio`, `destination_24h_to_72h_activity_ratio`, `destination_24h_to_72h_amount_ratio`, `origin_time_since_prev_tx`.
8. **Behavioral Deviation (`11`):** Mean ratios, clamped z-scores (`min_history_for_zscore=3`), above-historical-max flags, unusual-type flag, insufficient-history flags, `first_time_counterparty_indicator`, and `destination_activity_deviation`.
9. **Counterparty Relationships (`8`):** `previous_pair_transaction_count`, `previous_pair_total_amount`, `previous_pair_mean_amount`, `time_since_previous_pair_transaction`, `first_time_relationship_indicator`, `previous_reverse_direction_transaction_count`, `origin_counterparty_diversity`, `destination_sender_diversity`.
