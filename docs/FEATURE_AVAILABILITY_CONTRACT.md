# Feature Availability Contract (Pre-Transaction Authorization Boundary)

**Prediction-Time Boundary:** Immediately **before** a transaction at simulated hour `step = t` is authorized.

## Allowed Inputs at Scoring Time
- Current transaction attributes: `step`, `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`, `nameOrig`, `nameDest` (account IDs used strictly as lookup keys into `HistoricalState`, never as numeric features).
- Causal `HistoricalState` committed from strictly earlier steps (`step_hist < t`).

## Strictly Forbidden Inputs (Enforced in `scripts/validate_features.py` & Adversarial Tests)
- `isFraud` (ground-truth target — stored separately in `*_metadata.parquet`)
- `isFlaggedFraud` (legacy simulator flag)
- `newbalanceOrig` and `newbalanceDest` (post-transaction settlement outcomes)
- Any transaction or label from `step >= t` when scoring step `t`
- Any raw account identifier (`nameOrig`, `nameDest`) or `tx_id` inside feature Parquet files
