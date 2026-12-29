# Data Quality Report — PaySim (lightweight)

- **Total Rows Checked:** 261,111
- **Total Columns:** 11
- **Validation Passed (Zero Hard Errors):** `True` (0 hard errors)

## 1. Invalid Data Checks
- Missing columns: `[]`
- Unexpected columns: `[]`
- Invalid dtypes: `[]`
- Missing values: `{}`
- Infinite values: `{}`
- Invalid transaction types: 0
- Negative amounts: 0
- Negative balances: `{}`
- Invalid step (< 1): 0
- Invalid labels (not 0/1): `{}`
- Invalid account IDs: `{}`

## 2. Valid Unusual Data
- Exact duplicate rows: 0 (0.0%)
- Zero-amount rows: 0 (0.0%)

## 3. Potential Fraud Indicators (Preserved Intact)
- TRANSFER / CASH_OUT rows: 111,773 (42.8067%)
- Full origin balance drain rows: 58,162 (22.2748%)

## 4. Simulator-Specific Behavior (Preserved Intact)
- Origin balance math mismatches: 151,896 (58.173%)
- Destination balance math mismatches: 208,704 (79.9292%)
- Merchant destination zero balances (`M*`): 92,557 (35.4474%)

> PaySim frequently records 0.0 balances for 'M*' merchant destinations and exhibits balance-equation mismatches on simulated drains/cancels. These rows are preserved intact rather than removed.