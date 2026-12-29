# Data Leakage Prevention Specification

**Prediction Task:** Given only information realistically available **prior to transaction authorization**, estimate the probability/risk that a transaction is suspicious.  
**Last Updated:** 2026-12-28

---

## 1. Mandatory Excluded Columns Manifest

Enforced programmatically in [schema.py](file:///C:/Users/DELL/Desktop/FraudGraphAI/ml/data/schema.py) (`EXCLUDED_COLUMNS_MANIFEST` / `get_feature_manifest()`):

| Excluded Column / Artifact | Leakage Category | Reason for Mandatory Exclusion |
|---|---|---|
| `isFraud` | Target Variable | Ground-truth label; never allowed as input or historical target aggregate unavailable at scoring time. |
| `isFlaggedFraud` | Legacy Rule Leakage | Simulator policy flag (`TRANSFER > 200,000`); causes shortcut learning and leaks post-hoc rule output. |
| `newbalanceOrig` | Post-Transaction Outcome | Originator balance **after** settlement; does not exist before authorization and exposes simulator zeroing quirks. |
| `newbalanceDest` | Post-Transaction Outcome | Recipient balance **after** settlement; unavailable before authorization. |
| `nameOrig`, `nameDest` (raw IDs) | Entity Memorization | Raw account IDs must not be fed as ordinary numeric or high-cardinality one-hot features; used solely for causal historical/graph aggregation. |

---

## 2. Pipeline-Level Anti-Leakage Rules

1. **No Future Transactions in Historical Features:** Behavioral and graph features for a transaction at `step = t` must only aggregate events from `step < t` (within-step ordering is **not** assumed causal unless explicitly justified by dataset sequencing).
2. **No Fitting Preprocessing on Validation/Test Data:** Encoders, scalers, imputers, and class-imbalance handling (`class_weight`, `scale_pos_weight`, or resampling) are fitted **strictly on Train**.
3. **No Balancing Before Splitting:** Chronological splitting occurs **before** any resampling or weighting so natural class imbalance is preserved in Validation and Hold-Out Test partitions.
4. **No Retrospective Account Fraud Aggregates:** Account fraud counts computed during EDA are strictly retrospective and never fed into predictive features.
5. **Separated Retrospective Columns:** `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`, and `isFraud` remain stored in processed Parquet files solely for evaluation, quality auditing, and retrospective EDA.
6. **Module 3 Feature Matrix Isolation & Causal Parity:**
   - Predictive feature Parquets (`data/processed/features/v1/{train,validation,test}.parquet`) contain ONLY the `113` pre-authorization features (`validate_features.py` asserts zero forbidden columns).
   - Targets (`isFraud`) and identifiers (`tx_id`, `nameOrig`, `nameDest`) live in separate `*_metadata.parquet` files.
   - `FeatureEngineeringPipeline` enforces same-step isolation (all rows in `step == t` read frozen `HistoricalState` from `< t` before committing `step == t`), verified by 6 adversarial anti-leakage tests in [test_feature_engineering.py](file:///C:/Users/DELL/Desktop/FraudGraphAI/tests/features/test_feature_engineering.py).
