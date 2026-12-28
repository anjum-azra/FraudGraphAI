# Machine Learning, Graph & Explainability Pipeline: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Chronological Splitting & Anti-Leakage Architecture

### 1.1 PaySim Chronological Split
PaySim spans `step = 1..743`. Transactions are split strictly by complete `step` groups (never dividing a single `step` across partitions):
- **Configurable Initial Targets (Default `70% / 15% / 15%` in `configs/data.yaml`):**
  - **Train Split:** Earliest complete `step` groups totaling ~70% of transactions.
  - **Validation Split:** Subsequent complete `step` groups totaling ~15% of transactions — used exclusively for HPO, probability calibration, Isolation Forest percentile fitting, risk weight tuning, and cost-threshold selection.
  - **Hold-Out Test Split:** Final complete `step` groups totaling ~15% of transactions — touched **only once** per benchmark run; never used for preprocessing fitting, resampling, calibration, or threshold selection.
- Note: Alternative chronological ratios (e.g., `60% / 20% / 20%`) remain configurable in `configs/data.yaml`, provided exact boundary invariants hold and fraud counts per partition are verified.

### 1.2 Elliptic Bitcoin Chronological Split
Elliptic spans `time_step = 1..49` (~2-week windows):
- **Train Split:** `time_step <= 30`
- **Validation Split:** `31 <= time_step <= 38`
- **Hold-Out Test Split:** `39 <= time_step <= 49`
- **Label Handling:** Nodes with `class == "unknown"` remain in the directed transaction graph for structural topology features (`time_step <= s`), while supervised metrics and training loss operate strictly on labeled nodes (`1` = illicit, `2` = licit).

### 1.3 Strict Anti-Leakage Rules
1. **Causal Point-in-Time State:** Feature extraction iterates strictly in `(step_ts, tx_seq)` order. When computing features for transaction $t$, only transactions $t' < t$ exist in account history buffers and the NetworkX/Neo4j graph.
2. **Training-Only Fit:** `StandardScaler`/`RobustScaler`, one-hot encoders, class-imbalance handling (`scale_pos_weight`, `class_weight`, or optional SMOTE inside training fold only), and `IsolationForest` are fitted **only on the Train split**.
3. **Zero Future Label Leakage:** Graph node/community risk signals must **never** encode future fraud labels or current-split target averages. Only structural topology (centrality, degree, cycles, burstiness) and strictly past confirmed/ground-truth flags (when simulating delayed-label feedback with an explicit delay $\Delta_{label}$, disabled in pure zero-label benchmarks) are allowed.
4. **PaySim Balance Feature Discipline:** PaySim `newbalanceOrig` and `newbalanceDest` exist in the raw schema, though simulator artifacts around zeroed balances are explicitly documented. We expose both a standard feature set and an ablation/sensitivity check excluding post-transaction balance columns (`newbalanceOrig`, `newbalanceDest`) to verify models do not rely solely on simulator accounting quirks.

---

## 2. Point-in-Time Feature Engineering Specification

### 2.1 Transaction & Behavioral Features (`FeatureEngine`)

| Feature Group | Feature Name | Definition (Strictly Causal Prior to $t$) |
|---|---|---|
| **Native** | `amount`, `log1p_amount` | Current transaction amount and $\log(1 + \text{amount})$. |
| **Native** | `tx_type_*` | One-hot encoding of `TRANSFER`, `CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT`. |
| **Account Role** | `orig_is_merchant`, `dest_is_merchant` | Derived from `nameOrig`/`nameDest` prefix (`M` vs `C`). |
| **Pre-Tx Balance** | `oldbalance_orig`, `oldbalance_dest`, `orig_amount_to_balance_ratio`, `orig_zero_balance_flag` | Computed strictly from pre-transaction balances (`amount / (oldbalance_orig + 1e-6)`). |
| **Frequency & Velocity** | `orig_tx_count_1h`, `orig_tx_count_6h`, `orig_tx_count_24h`, `orig_tx_count_7d` | Count of prior transactions initiated by `orig` in sliding step windows $[t-w, t)$. |
| **Rolling Amount Stats** | `orig_amt_sum_24h`, `orig_amt_mean_24h`, `orig_amt_std_24h`, `orig_amt_max_24h` | Rolling stats over prior `orig` outgoing transactions in last 24 steps. |
| **Recency** | `orig_time_since_last_tx`, `dest_time_since_last_tx` | `step_t - step_prev` (or sentinel `-1` + `is_first_tx` flag if unseen). |
| **Activity Velocity** | `orig_velocity_ratio_1h_vs_24h` | `(orig_tx_count_1h + 1e-3) / ((orig_tx_count_24h / 24.0) + 1e-3)`. |
| **In/Out Counts** | `orig_out_count_hist`, `orig_in_count_hist`, `dest_in_count_hist`, `dest_out_count_hist` | Cumulative incoming/outgoing counts strictly prior to $t$. |
| **Counterparty Diversity** | `orig_unique_dest_hist`, `dest_unique_orig_hist`, `is_new_counterparty` | Distinct prior counterparties and whether edge `(orig, dest)` has occurred before $t$. |
| **Historical Deviation** | `orig_amount_zscore_hist`, `orig_amount_ratio_hist_mean` | `(amount - hist_mean) / (hist_std + 1e-6)` using only `orig`'s past outgoing transactions. |

### 2.2 Graph Intelligence Features (`GraphEngine` — Strictly Causal $G_{< t}$)

| Graph Feature / Algorithm | Definition & Implementation |
|---|---|
| **Degree Centrality** | `orig_out_degree`, `orig_in_degree`, `dest_in_degree`, `dest_out_degree`, plus normalized degree centralities on active subgraph. |
| **PageRank** | Periodic/incremental weighted PageRank (`alpha=0.85`) updated on step boundaries (`step - 1`) so step `step` transactions only see PageRank from `<= step - 1`. |
| **Connected Components** | Weakly Connected Component (WCC) size for `orig` and `dest`, plus whether `orig` and `dest` already share a component prior to $t$. |
| **Community Detection** | Louvain / greedy modularity communities recomputed on step checkpoints; features include `same_community_flag` and `community_size`. |
| **Bounded Cycle Detection** | Bounded DFS (max depth 4, max visited nodes cap per query) checking whether adding `(orig -> dest)` closes a cycle (`dest ~> orig` path of length 1..3 in recent window). |
| **Multi-Hop Neighborhood** | 1-hop & 2-hop ego-network node count, edge count, and **local network density** $\frac{|E_{2hop}|}{|V_{2hop}|(|V_{2hop}| - 1)}$ around `orig` and `dest`. |
| **Suspicious Pattern Indicators** | Heuristic structural flags: (a) **Rapid Pass-Through / Mule Chain** (incoming transfer followed rapidly by outgoing transfer of $\ge 80\%$ value), (b) **High Fan-In Hub** (many distinct senders in short window), (c) **High Fan-Out Smurfing** (burst of split transfers to new counterparties). |
| **Temporal Graph Features** | `pair_prior_tx_count`, `pair_recency_steps`, `orig_recent_edge_burstiness` (coefficient of variation of inter-edge times), and 24h vs lifetime edge growth rate. |

> **Neo4j Optional Adapter:** `NetworkXGraphStore` is the default engine. In Advanced profile, `Neo4jGraphStore` implements the identical `GraphStore` protocol via Cypher queries bounded by `edge.step_ts < current_step` for large persistent graphs.

---

## 3. Model Zoo, Optimization & Calibration

### 3.1 Models Implemented & Compared
1. **Logistic Regression (Baseline):** `LogisticRegression(class_weight="balanced", max_iter=1000)` with `StandardScaler`.
2. **Random Forest:** `RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED)`.
3. **XGBoost:** `XGBClassifier(scale_pos_weight=neg/pos, tree_method="hist", eval_metric="aucpr", random_state=SEED)`.
4. **LightGBM:** `LGBMClassifier(scale_pos_weight=neg/pos, random_state=SEED)`.
5. **Isolation Forest (Unsupervised Anomaly Detection):** `IsolationForest(contamination="auto", random_state=SEED)` fitted on training feature space (without labels) to detect structural/behavioral outliers; outputs negated `decision_function` normalized on Validation set via empirical CDF / min-max clipping.

### 3.2 Hyperparameter Optimization & Calibration
- **HPO:** Deterministic Optuna study (fixed `TPESampler(seed=SEED)`) or bounded grid search maximizing **Validation PR-AUC** (never accuracy). Budget configurable per profile (`n_trials=15` lightweight, `n_trials=50` full).
- **Probability Calibration:** `CalibratedClassifierCV` (`method="isotonic"` or `"sigmoid"` selected by lowest Validation Brier Score / ECE) fitted strictly on the **Validation split** (`cv="prefit"` or out-of-fold validation predictions) so test probabilities reflect true empirical risk without test leakage.

---

## 4. Combined Risk Scoring Engine

The `RiskScoringEngine` combines four normalized `[0.0, 1.0]` sub-scores:
1. $s_{ml} \in [0, 1]$: Calibrated supervised model probability.
2. $s_{anom} \in [0, 1]$: Empirical quantile-normalized Isolation Forest anomaly score fitted on Validation distribution.
3. $s_{graph} \in [0, 1]$: Weighted combination of bounded cycle closure, rapid pass-through motif, 2-hop density spike, and PageRank/fan-in z-score.
4. $s_{behav} \in [0, 1]$: Normalized behavioral deviation (velocity ratio burst, historical amount z-score, new counterparty + large amount).

$$\text{CombinedRisk} = w_{ml} s_{ml} + w_{anom} s_{anom} + w_{graph} s_{graph} + w_{behav} s_{behav}, \quad \sum w_i = 1$$

### 4.1 Cost-Model Threshold Optimization
Given configurable operational costs on the Validation split:
- $C_{FP}$: Cost of investigating a false positive alert (analyst review time + customer friction, default e.g. `1.0`).
- $C_{FN}$: Cost of missing a fraudulent transaction (default e.g. `25.0`, or proportional to amount).

We sweep threshold $\tau \in [0.01, 0.99]$ on Validation scores to minimize expected cost:
$$\tau^* = \arg\min_{\tau} \left( C_{FP} \cdot FP(\tau) + C_{FN} \cdot FN(\tau) \right)$$
Risk tiers are mapped relative to $\tau^*$ and high-precision cutoffs:
- `LOW`: $< 0.5 \tau^*$
- `MEDIUM`: $[0.5 \tau^*, \tau^*)$ (triage watch)
- `HIGH`: $[\tau^*, \tau_{critical})$ (generates priority Fraud Alert)
- `CRITICAL`: $\ge \tau_{critical}$ (e.g., validation precision $\ge 0.80$ or top-1% cost percentile; priority escalation)

### 4.2 Uncertainty Estimation
Each assessment reports `uncertainty_score` $\in [0, 1]$ and `uncertainty_reason` derived from:
- Disagreement across component scores ($\text{std}([s_{ml}, s_{anom}, s_{graph}, s_{behav}])$).
- Proximity to decision threshold $\tau^*$.
- Cold-start indicator (e.g., `orig_out_count_hist == 0` -> higher epistemic uncertainty due to lack of account baseline).

---

## 5. SHAP Explainability & Grounded Reporting

- **Explainers:** `shap.TreeExplainer` for RF/XGBoost/LightGBM; `shap.LinearExplainer` for Logistic Regression. Background dataset = fixed-seed stratified sample (e.g., 200 rows) from **Training** split.
- **Per-Transaction Payload:**
  - `base_value` and exact additive SHAP values summing to log-odds/probability margin.
  - Top $K$ positive (risk-increasing) and negative (risk-mitigating) contributors with raw observed values.
  - Sub-score breakdown (`s_ml`, `s_anom`, `s_graph`, `s_behav`).
  - 2-hop Cytoscape subgraph + triggered graph motifs.
  - **Deterministic Narrative Template:** Generates human-readable sentences referencing only verified SHAP values, observed transaction numbers, and detected graph motifs, ending with the mandatory human-review disclaimer.

---

## 6. MLOps Lifecycle & Quality Gates

- **MLflow:** Logs parameters, random seeds, dataset hash, feature schema version, validation & test metrics, calibration curve artifacts, SHAP global summary, and registers artifacts in Model Registry.
- **DVC:** Tracks raw/sampled dataset manifests and reproducible training pipeline stages (`dvc.yaml`).
- **Evidently:** Computes feature drift (PSI / Wasserstein / KS test) and prediction score drift comparing recent scored windows against the reference training baseline.
- **Prefect Flows:** `drift_monitor_flow` and `retraining_pipeline_flow`.
- **Champion–Challenger Quality Gates (All Must Pass Before Promotion):**
  1. Challenger Test/Hold-out **PR-AUC** $\ge$ Champion PR-AUC $-\epsilon$ (no regression beyond tolerance, e.g., `0.005`, or strictly improved on refreshed window).
  2. Challenger **FPR** at target recall $\le$ Champion FPR $+ 0.005$.
  3. Challenger **Expected Cost Loss** $\le$ Champion Cost Loss.
  4. Challenger **Calibration Brier Score** $\le 0.15$ (or $\le$ Champion + `0.01`).
  5. Challenger **P95 Inference Latency** within SLA budget (`<= 50 ms` single-tx).
  6. **Leakage & Determinism Suite** exits with 0 failures.
- **Rollback:** Instant pointer swap in `model_versions` + MLflow stage transition, creating an immutable `audit_logs` entry.
