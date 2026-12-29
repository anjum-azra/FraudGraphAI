# Data Dictionary: PaySim Dataset

**Dataset:** PaySim Synthetic Mobile Money Transactions  
**Source:** `https://www.kaggle.com/datasets/ealaxi/paysim1` (Lopez-Rojas et al., 2016)  
**License:** CC BY-SA 4.0 (synthetic simulation calibrated on mobile money logs)  
**Disclosure:** PaySim contains **simulated** financial transactions, not actual private banking records.

---

## 1. Column-by-Column Data Dictionary

Defined canonically in [schema.py](file:///C:/Users/DELL/Desktop/FraudGraphAI/ml/data/schema.py):

| Column | Type | Business Meaning | Example Values | Missing-Value Policy | Pre-Auth Available? | Model Training Suitability | Potential Data Leakage Risks |
|---|---|---|---|---|---|---|---|
| `step` | `int32` | Simulated time unit (~1 hour per step, `1..743`). | `1, 24, 350, 743` | Required non-null positive int | Yes | Temporal ordering, chronological split, window features | Random shuffling leaks future steps |
| `type` | `string` | Operation channel: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`. | `TRANSFER`, `PAYMENT` | Required valid category | Yes | Eligible after training-only encoding | Low if fitted on train split only |
| `amount` | `float64` | Transaction monetary amount in simulated currency units. | `181.00`, `186100.00` | Required finite float `>= 0` | Yes | Eligible primary numeric & log/rolling feature | Rolling history must strictly precede `step` |
| `nameOrig` | `string` | Originator account ID (`C...` Customer, `M...` Merchant). | `C1231006815` | Required non-empty ID | Yes | Identifier for graph edges & causal history only; **NOT** raw feature | Direct encoding causes account memorization |
| `oldbalanceOrg` | `float64` | Originator balance immediately before transaction. | `170136.00`, `0.00` | Required finite `>= 0` | Yes | Eligible pre-tx balance feature | Watch simulator zero-balance patterns |
| `newbalanceOrig` | `float64` | Originator balance **after** transaction settlement. | `160296.36`, `0.00` | Required finite float | **No** | **EXCLUDED** from pre-auth models (EDA only) | **CRITICAL:** post-tx outcome leaks settlement/fraud drain |
| `nameDest` | `string` | Recipient account ID (`C...` Customer, `M...` Merchant). | `M1979787155`, `C38997010` | Required non-empty ID | Yes | Graph edge endpoint & prefix (`M` vs `C`) only | Direct encoding causes memorization |
| `oldbalanceDest` | `float64` | Recipient balance before transaction (often `0.0` for `M*`). | `0.00`, `21182.00` | Required finite `>= 0` | Yes | Eligible with merchant-zero caveat | Low as pre-tx value |
| `newbalanceDest` | `float64` | Recipient balance **after** transaction settlement. | `0.00`, `40392.41` | Required finite float | **No** | **EXCLUDED** from pre-auth models (EDA only) | **CRITICAL:** post-tx state unavailable at authorization |
| `isFraud` | `int8` | Target label (`1` = simulated fraud, `0` = genuine). | `0`, `1` | Required `{0, 1}` | **No** | **TARGET VARIABLE ONLY** | Total leakage if used in features |
| `isFlaggedFraud` | `int8` | Simulator legacy flag (`TRANSFER` > `200,000`). | `0`, `1` | Required `{0, 1}` | **No** | **EXCLUDED** from model inputs | Shortcut learning / policy leakage |

---

## 2. Transaction Types

1. **`CASH_IN`**: Depositing funds into an account via an agent/merchant.
2. **`CASH_OUT`**: Withdrawing funds from an account (common second leg of fraud cash-out chains).
3. **`DEBIT`**: Traditional debit/withdrawal operation.
4. **`PAYMENT`**: Customer payment to a merchant (`M*` destination).
5. **`TRANSFER`**: Account-to-account transfer (common initial account-takeover/layering leg).

---

## 3. Independent Future Graph Benchmark (Not Merged)

- **Elliptic Bitcoin** (`ellipticco/elliptic-data-set`) is documented strictly as a separate future graph-learning benchmark (`txId`, `time_step 1..49`, 166 anonymized features, directed UTXO edges). It is **never merged** with PaySim.
