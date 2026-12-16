# Evaluation & Benchmarking Strategy: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Core Evaluation Principles

1. **Zero Fabricated Results:** All metrics, confusion matrices, PR/ROC curves, and latency measurements are generated exclusively by executing the benchmark suite against persisted artifacts and chronological hold-out data.
2. **Never Select by Accuracy:** Because PaySim fraud prevalence is ~0.129% (and Elliptic illicit rate among labeled nodes is ~9.8%), a naive all-zero classifier achieves >99.8% accuracy on PaySim. Model selection **never** uses accuracy.
3. **Honest Reporting of Negative Results:** If graph features or combined ensembles fail to outperform tabular gradient boosting on a given split or latency budget, the benchmark report must document that result transparently along with root-cause hypotheses.
4. **Identical Hold-Out Split:** Approaches A, B, C, and D are evaluated on the exact same chronological test rows (`PaySim` test window) so every delta is directly comparable.

---

## 2. Benchmarking Matrix

### 2.1 Primary Transaction Benchmark (PaySim Hold-Out Test Set)

| Approach | Description | Features Used | Purpose |
|---|---|---|---|
| **Approach A** | **Baseline** | Transaction-native features only (`amount`, `type`, pre-tx balances); **Logistic Regression** | Establishes linear baseline and floor PR-AUC. |
| **Approach B** | **Tabular ML (No Graph)** | Transaction-native + point-in-time behavioral/velocity features; **Random Forest, XGBoost, LightGBM** | Measures value of causal behavioral history without graph topology. |
| **Approach C** | **Graph-Augmented ML** | Approach B features + point-in-time **Graph Intelligence features** (centrality, PageRank, components, communities, bounded cycles, 2-hop density, temporal edge stats); **RF, XGBoost, LightGBM** | Directly tests whether graph features improve fraud detection over tabular behavioral ML. |
| **Approach D** | **Combined Intelligence Engine** | Calibrated Approach C best model + **Isolation Forest** anomaly score + **Graph pattern risk score** + **Behavioral risk score** via Cost-Aware Risk Engine | Evaluates whether multi-signal risk aggregation & cost thresholding outperform single-model scoring. |

*Additional Sensitivity Ablation (Recorded in Benchmark Report):* PaySim evaluation with and without post-transaction balance columns (`newbalanceOrig`, `newbalanceDest`) to quantify sensitivity to PaySim simulator balance-zeroing artifacts.

### 2.2 Independent Graph Benchmark (Elliptic Bitcoin Hold-Out Test Set: `time_step 39..49`)
Because Elliptic is a native Bitcoin transaction DAG with anonymized features:
- Compare **Local-Only Features (`feat_1..93`)** vs. **Local + Aggregated Neighbor Features (`feat_1..165`) + Computed Causal Graph Topology** (degree, PageRank, component size, 2-hop density computed on `time_step <= s`) across LR, RF, XGBoost, LightGBM, and Isolation Forest.
- Evaluate strictly on labeled nodes (`class` in `1, 2`) while keeping `unknown` nodes in the graph topology.

---

## 3. Evaluation Metrics Suite

| Metric Category | Metrics Computed | Selection / Diagnostic Role |
|---|---|---|
| **Ranking / Imbalance** | **PR-AUC (Average Precision)** *(Primary)*, **ROC-AUC** | PR-AUC measures precision-recall trade-off under extreme imbalance without distortion from massive true-negative counts. |
| **Operational Threshold** | **Precision**, **Recall**, **F1-Score**, **False Positive Rate (FPR)**, **Recall @ 1% FPR**, **Recall @ 0.5% FPR** | Measures investigator alert workload vs. fraud capture rate. |
| **Business / Cost** | **Expected Cost Loss** ($C_{FP} \cdot FP + C_{FN} \cdot FN$), **Cost Savings vs. Baseline** | Aligns threshold selection with realistic investigation vs. missed-fraud cost asymmetry. |
| **Confusion Matrix** | `TP`, `FP`, `TN`, `FN` counts at chosen threshold $\tau^*$ | Full transparency into alert volume. |
| **Calibration Quality** | **Brier Score**, **Expected Calibration Error (ECE, 10 bins)** | Ensures predicted probabilities are trustworthy risk indicators. |
| **Systems Performance** | **Single-Tx Inference Latency (P50, P95, P99 ms)**, **Batch Throughput (tx/sec)** | Validates feasibility for real-time scoring SLA. |

---

## 4. Automated Integrity & Anti-Leakage Verification

Every benchmark run automatically executes pre-flight integrity checks and embeds pass/fail status into the generated benchmark artifact:
1. **Chronological Boundary Check:** Assert `max(train.step) < min(val.step)` and `max(val.step) < min(test.step)`.
2. **Causal Feature Invariance Test:** Inject a synthetic future high-value fraud transaction for an account at `step = T + 5` and assert that computed features for that account at `step = T` are bit-for-bit identical.
3. **Target-Free Graph Check:** Assert `GraphEngine` receives zero label columns during feature extraction.
4. **Determinism Check:** Re-running training and scoring with the same `SEED` yields identical metrics within floating-point tolerance (`1e-9`).

---

## 5. Benchmark Output & Reporting Format

Each benchmark execution writes:
1. Database records in `benchmark_runs` (read live by the **Benchmark Results** UI page).
2. A timestamped JSON artifact (`artifacts/benchmarks/benchmark_<run_id>.json`) containing full split metadata, sample sizes, fraud counts, metrics, confusion matrices, PR/ROC curve points, and latency histograms.
3. A generated Markdown summary report (`artifacts/benchmarks/benchmark_<run_id>.md`) directly formatted from the JSON artifact—zero manual edits or hardcoded tables.
