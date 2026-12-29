# Data Quality Report: PaySim Pipeline

**Status:** Pipeline Implemented & Verified on Test Fixtures — **Actual PaySim CSV Execution Pending Local Dataset Download**  
**Last Updated:** 2026-12-28

---

## 1. Execution & Dataset Availability Notice

- The automated data quality validation module ([validation.py](file:///C:/Users/DELL/Desktop/FraudGraphAI/ml/data/validation.py)) is implemented and verified on deterministic test fixtures (`tests/data/test_paysim_pipeline.py`).
- **Actual PaySim CSV Status:** `data/raw/PS_20174392719_1491204439457_log.csv` is **not present** on this machine and Kaggle API credentials are not configured. Therefore, **zero fabricated PaySim quality counts are reported here**.
- Once you download the CSV and run:
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_module2_pipeline.py --profile lightweight
  ```
  actual counts and percentages will be written to `reports/data_quality/quality_report.json` and `reports/data_quality/quality_report.md`.

---

## 2. Automated Quality Checks & Classification Taxonomy

`validate_paysim_dataframe()` strictly separates four categories without dropping suspicious outliers:

1. **Invalid Data (Hard Errors):**
   - Missing required PaySim columns or unexpected extra columns.
   - Non-numeric / unparseable numeric cells (`step`, `amount`, balances, labels).
   - Missing (`NaN`) or infinite (`inf`/`-inf`) values.
   - Invalid `type` outside `{CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}`.
   - Negative `amount` or negative balances, `step < 1`, labels outside `{0, 1}`, or malformed account IDs (`not ^[CM]\d+$`).
2. **Valid Unusual Data (Investigated, Not Blindly Dropped):**
   - Exact duplicate rows (`df.duplicated().sum()`).
   - Zero-amount transactions (`amount == 0`).
3. **Potential Fraud Indicators (Preserved Intact):**
   - `TRANSFER` and `CASH_OUT` volume share.
   - Full origin balance drains (`oldbalanceOrg > 0` and `newbalanceOrig == 0`).
4. **Simulator-Specific Behavior (Preserved Intact):**
   - Origin/destination balance arithmetic mismatches (`|newbalanceOrig - (oldbalanceOrg ± amount)| > 0.01`).
   - Unrecorded `0.0` balances on `M*` merchant destinations.
