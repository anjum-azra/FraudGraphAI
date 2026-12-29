# Feature Engineering Architecture: FraudGraph AI

**Module:** Module 3 (v1)  
**Dataset:** PaySim Synthetic Mobile Money (`lightweight` contiguous window: steps `1..14`, `261,111` rows)  
**Last Updated:** 2026-12-28

---

## 1. Design Principles

1. **Zero Training–Serving Skew:** Both offline batch feature generation (`transform_dataframe_chronologically`) and single-transaction sequential replay (`transform_single_transaction`) invoke the identical `compute_transaction_feature_dict()` function and `HistoricalState`.
2. **Same-Step Isolation:** PaySim provides hourly integer `step` timestamps without guaranteed sub-hourly ordering. All transactions within `step == t` are scored against the frozen `HistoricalState` from steps `< t`, and state is updated **only after** the full step `t` is scored.
3. **Chronological State Continuity:** State flows `train (steps 1..12) -> validation (step 13) -> test (step 14)` using only pre-authorization transaction attributes (`amount`, `type`, `nameOrig`, `nameDest`, `oldbalanceOrg`, `oldbalanceDest`), never future rows or `isFraud` labels.
4. **Training-Only Preprocessing Fit:** `OneHotEncoder`, `SimpleImputer`, and `StandardScaler` are fitted strictly on `train` and serialized via `joblib` (`artifacts/preprocessing/`).

---

## 2. Historical State & Bounded Rolling Windows

- **Welford Online Variance (`AccountHistory`):** Maintains `out_mean`, `out_m2`, `in_mean`, `in_m2` in $O(1)$ memory per account without storing unbounded raw amount arrays.
- **Bounded Rolling Queues (`out_window`, `in_window`):** `deque[RollingWindowEvent]` pruned on every commit where `event.step < current_step - 72`, supporting `1h`, `6h`, `24h`, and `72h` rolling aggregations obeying `t - w <= step_hist < t`.
- **Pairwise Counters (`PairHistory`):** Tracks `(orig, dest)` interaction counts, amounts, last step, and reverse `(dest, orig)` counts in $O(1)$ dictionary lookups.

---

## 3. Feature Groups for Ablation Experiments

| Group Key | Feature Count | Contents |
|---|---|---|
| `A_transaction_baseline` | **17** | Eligible raw tx, pre-tx balance, amount ratios, and OHE `type_*`. |
| `B_transaction_and_temporal` | **23** | Group A + simulated step, elapsed hours, hour-of-day, day index, `hour_sin`, `hour_cos`. |
| `C_behavioral_enhanced` | **105** | Group B + lifetime account profiles, 1/6/24/72h rolling windows, velocity ratios, and behavioral deviations. |
| `D_relationship_enhanced` | **113** | Group C + causal `(orig, dest)` pair count/amount/recency, reverse-direction count, and diversity. |
| `E_graph_enhanced_reserved` | **0 (Reserved)** | Reserved for Module 6 advanced graph intelligence (PageRank, communities, cycles). |
| `no_balance_ablation` | **105** | Group D excluding `oldbalance*` and balance-ratio derivations (simulator robustness check). |
| `no_absolute_time_ablation` | **110** | Group D excluding `simulated_step`, `elapsed_simulation_hours`, and `simulated_day_index`. |
