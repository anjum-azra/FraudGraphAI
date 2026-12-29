# Feature Quality Report (Measured on PaySim Lightweight Train Partition)

**Source:** [feature_quality.json](file:///C:/Users/DELL/Desktop/FraudGraphAI/reports/features/feature_quality.json)  
**Partition:** `train` (`steps 1..12`, `182,111` rows × `113` features)

---

## 1. Integrity & Missingness
- **Missing (`NaN`) Features:** `0` (`missing_value_pct = {}`)
- **Infinite Values:** `0` (`infinite_value_counts = {}`)
- **Target/ID Leakage Check (`validate_features.py`):** Passed across `train`, `validation`, and `test`.

## 2. Genuine Data Findings & Cold-Start Prevalence
- **Cold-Start Accounts (Real PaySim Discovery):**
  - `origin_cold_start_pct`: **`99.9984%`**
  - `destination_cold_start_pct`: **`58.7153%`**
  - *Why:* In PaySim steps `1..12`, nearly every originating `nameOrig` account appears only once (`261,103` unique originators across `261,111` rows in `1..14`), whereas destination `nameDest` accounts repeat frequently (`41.28%` warm-start in train!).
- **Constant Features (`24` in train steps `1..12`):** Driven directly by PaySim's single-use originators (`origin_previous_incoming_count`, `origin_transaction_amount_zscore`, `previous_pair_transaction_count`, etc.), `origin_is_merchant` (`0.0`), and `simulated_day_index` (`0.0` since steps `1..12` all fall in simulated Day 0).
- **Near-Constant Features (`34`):** Origin-side outgoing/rolling stats (due to `99.9984%` origin cold start).
- **Duplicate / Collinear Pairs:** E.g., `destination_is_merchant` == `type_PAYMENT` (`r = 1.0`) because only `PAYMENT` transactions target `M*` accounts in this PaySim window; destination `24h` == `72h` totals inside steps `1..12` (`< 24h` span).
- **Policy Decision:** Constant and collinear features are documented transparently rather than blindly dropped, because tree-based models (RF/XGBoost/LightGBM) vs. Logistic Regression in Module 4 respond differently to collinearity and full-dataset runs (`> 24` steps) activate multi-day variance.

## 3. Training-Only Exploratory Associations (Non-Causal)
Top observed Spearman correlations with `isFraud` in `train`: `type_TRANSFER` (`+0.0408`), `amount_exceeds_available_balance` (`-0.0266`), `simulated_step` (`-0.0265`), `hour_cos` (`+0.0265`), `origin_balance_after_hypothetical_transfer` (`-0.0235`), `destination_is_merchant` / `type_PAYMENT` (`-0.0214`). *(Descriptive only; predictive utility is evaluated in Module 4.)*
