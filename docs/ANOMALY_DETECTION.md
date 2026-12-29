# Module 5: Unsupervised Anomaly Detection

**Profile Verified:** `lightweight` (Real PaySim CSV `PS_20174392719_1491204439457_log.csv`, SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`)  
**Dataset & Feature Versions:** `paysim-lightweight` · Feature Version `v1` (`113` causal pre-authorization features)  
**Chronological Partition Sizes:**
- **Train (`steps 1..12`):** `182,111` transactions (fitted **strictly without fraud labels**)
- **Validation (`step 13`):** `37,515` transactions (`14` fraud)
- **Held-Out Test (`step 14`):** `41,485` transactions (`12` fraud)

> **Critical Risk Interpretation Rule:** Normalized anomaly scores (`0–100`) measure statistical unusualness relative to the Training distribution—**NOT** a fraud probability (`90/100` does **not** mean `90%` chance of fraud), and anomaly flags are **not** proof of criminal activity.

---

## 1. Anomaly Detection Architecture

Module 5 (`ml/anomaly/`) complements Module 4 supervised classifiers by scoring structural unusualness without relying on historical fraud labels during fitting:

1. **`ml/anomaly/detectors.py`:**
   - **Isolation Forest (`isolation_forest_v1` — Primary):** `100` isolation trees (`max_samples=2048`, `contamination="auto"`, `random_state=42`, `n_jobs=2`) trained on all `182,111` unscaled training rows without labels. Raw anomaly score = `-decision_function(X)`.
   - **Local Outlier Factor (`local_outlier_factor_v1` — Secondary):** `LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=2)` fitted on a deterministic bounded sample of `15,000` standardized training rows (`requires_scaling=True`) to prevent quadratic memory/CPU bottlenecks on Windows.
   - **Statistical Baseline (`statistical_baseline_v1` — Interpretable):** Pure NumPy composite score (`0.25*Z + 0.30*MAD_Z + 0.25*IQR + 0.20*Behavior/Velocity`, clipped at `clip_z=10.0`) fitted strictly on Training medians, MADs, means, standard deviations, and IQR fences with zero-variance masks (`std > 1e-9`) and cold-start safety.
   - **Label-Assisted Novelty Experiment (`isolation_forest_genuine_novelty_v1`):** Fitted on `181,970` non-fraud training rows (`y_train == 0`) explicitly tagged `label_assisted_novelty=True` and excluded from unsupervised winner selection.
2. **`ml/anomaly/normalizer.py` (`ScoreNormalizer`):** Fits `[1st, 99.5th]` percentile bounds strictly on raw Training anomaly scores and clips inference scores safely into `[0.0, 100.0]`.
3. **`ml/anomaly/thresholding.py`:** Evaluates Training score percentiles (`P95`, `P99`, `P99.5`, `P99.9`), a `1.0%` Validation alert-capacity budget (`80.4369`), and a Validation cost-sensitive grid (`cost_fp=1.0`, `cost_fn=25.0`) without touching Test labels.
4. **`ml/anomaly/explainer.py` & `ml/anomaly/predictor.py` (`AnomalyDetectorPredictor`):** Verifies SHA-256 checksums, blocks forbidden leakage columns (`isFraud`, `isFlaggedFraud`, `newbalance*`, `name*`, `tx_id`), enforces exact column order, supports batch/single/raw-tx inference, and emits factual behavioral indicators grounded in observed feature values.

---

## 2. Actual Detector Comparison Results (Validation `step 13`, `37,515` tx)

Evaluated at each detector's **Training P99 threshold** on `D_relationship_enhanced` (`113` features):

| Detector | Fit Rows | Val PR-AUC | Val ROC-AUC | Precision@P99 | Recall@P99 | FPR@P99 | Train (s) | Single P95 (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`isolation_forest_v1` (Unsupervised) ★** | `182,111` | **`0.002802`** | `0.839730` | `0.0000` | `0.0000` | `0.005680` | `9.253` | `85.80` | `5.7295` |
| `local_outlier_factor_v1` (`novelty=True`) | `15,000` | `0.000418` | `0.567627` | `0.0002` | `0.2143` | `0.354284` | `7.808` | `48.01` | `8.0120` |
| `statistical_baseline_v1` (`Z+MAD+IQR+Vel`) | `182,111` | `0.000806` | `0.623924` | `0.0000` | `0.0000` | `0.001947` | `11.766` | `1.38` | `0.0111` |
| `isolation_forest_genuine_novelty_v1` *(Label-Assisted)* | `181,970` | `0.002356` | `0.844486` | `0.0000` | `0.0000` | `0.004960` | `6.973` | `96.29` | `5.5665` |

**Why `isolation_forest_v1` was selected:** Among purely unsupervised detectors, Isolation Forest delivered the strongest Validation PR-AUC (`0.002802`) and ROC-AUC (`0.839730`), outperforming LOF (`0.5676` ROC-AUC, `35.4%` FPR shift on unseen validation step) and the linear statistical baseline (`0.6239` ROC-AUC).

### Feature-Group Comparison (`Isolation Forest` on Validation)
| Feature Subset | Features | Train (s) | Val PR-AUC | Val ROC-AUC | F1@Train-P99 | FPR@Train-P99 |
|---|---:|---:|---:|---:|---:|---:|
| `A_transaction_baseline` | `17` | `6.449` | `0.036306` | `0.928356` | `0.050955` | `0.007786` |
| **`B_transaction_and_temporal`** | `23` | `3.714` | **`0.045122`** | `0.925370` | `0.108108` | `0.001493` |
| `C_behavioral_enhanced` | `105` | `7.080` | `0.001893` | `0.821833` | `0.000000` | `0.004987` |
| `D_relationship_enhanced` | `113` | `4.736` | `0.002886` | `0.840231` | `0.000000` | `0.005360` |
| `no_balance_ablation` | `105` | `5.177` | `0.001800` | `0.810330` | `0.000000` | `0.004613` |

**Curse of Dimensionality Insight:** On `113` sparse cold-start/rolling features (`99.998%` origin cold start), random Isolation Forest splits dilute signals from core amount/balance/temporal dimensions. Compact `Group B` (`23` features) improved Isolation Forest PR-AUC over 15× (`0.0451` vs `0.0029`) and ROC-AUC (`0.9254` vs `0.8402`).

---

## 3. Threshold Analysis, Score Distributions & Held-Out Test Evaluation

- **Score Distributions (`selected_anomaly_v1`):**
  - Validation (`n=37,515`): Genuine median **`22.27`** (`max 100.0`) vs Fraud median **`53.06`** (`max 81.28`).
  - Held-Out Test (`n=41,485`): Genuine median **`21.02`** (`max 100.0`) vs Fraud median **`61.97`** (`max 75.27`).
- **Threshold Comparison (Validation Only):**
  - `train_p95` (`57.77`): Recall `0.4286`, Precision `0.0037`, `1,620` alerts (`4.32%`), cost `1,814.0`.
  - `capacity_budget_1pct` (`80.44`): Recall `0.0714`, Precision `0.0027`, `376` alerts (`1.00%`), cost `700.0`.
  - `train_p99` (`87.97`): Recall `0.0000`, `213` alerts (`0.57%`), cost `563.0`.
  - **Frozen Selected Threshold (`99.5`):** Minimized Validation expected cost within the `1.0%` capacity budget (`101` alerts, `0.2692%` alert rate, `cost 451.0`).
- **Frozen Held-Out Test Result (`step 14`, `n=41,485`, `12` fraud):**
  - **PR-AUC:** `0.002830` | **ROC-AUC:** `0.857434`
  - **Flagged Anomalies:** `133` (`0.3206%` anomaly rate: `41` `CASH_IN`, `57` `CASH_OUT`, `2` `DEBIT`, `0` `PAYMENT`, `33` `TRANSFER`)
  - **At `99.5` Threshold:** `TP=0`, `FP=133`, `TN=41,340`, `FN=12`, `FPR=0.003207` (`Expected Cost = 433.0`)
  - **Benchmarks:** Total pipeline `349.353s`, `1,667.08 MB` peak traced memory; `selected_anomaly_v1` test batch `1,790.09 ms` (`23,174.77 tx/s`), single-tx latency `59.87 ms` P50 / `67.65 ms` P95 / `89.26 ms` P99 (`5.7295 MB`).

---

## 4. Supervised (M4) vs Unsupervised (M5) Overlap & Honest Verdict

Comparing frozen M4 (`Random Forest [isotonic] @ 0.34`) against frozen M5 (`Isolation Forest @ 99.5`):

| Split | Caught by Both | Supervised Only TP | Anomaly Only TP | Missed by Both | Extra Anomaly Genuine FPs | Extra Alert Volume |
|---|---:|---:|---:|---:|---:|---:|
| **Validation (`step 13`)** | `0` | `12` | `0` | `2` | `+101` | `+0.2692%` |
| **Held-Out Test (`step 14`)** | `0` | `12` | `0` | `0` | `+133` | `+0.3206%` |

**Honest Assessment:** On PaySim, `selected_anomaly_v1` flagged **zero additional fraud** beyond `selected_model_v1` while adding `101` Validation / `133` Test false-positive alerts (`justifies_additional_fp_at_25_to_1_cost = false`). Why? Fraudulent transactions in PaySim had elevated anomaly scores (median `53–62/100` vs genuine `21–22/100`, ROC-AUC `0.857`), yet the most extreme global outliers (`>= 99.5`) were high-volume genuine `CASH_IN`/`CASH_OUT`/`TRANSFER` transactions. Therefore, unsupervised anomaly detection should **not** be deployed as a standalone OR-gate trigger over the supervised model on known PaySim patterns; instead, it serves as a **continuous structural unusualness signal (`0–100`)** for downstream risk fusion (Module 7) and novel-pattern monitoring, and would benefit from compact feature selection (`Group B`, `23` features) in future tuning.

---

## 5. Reproducible Windows Execution Commands

```powershell
# Train IF, LOF (novelty=True), Statistical Baseline + evaluate Validation & Test once
.\.venv\Scripts\python.exe scripts/train_anomaly.py

# Re-verify frozen selected_anomaly_v1 artifact without retraining
.\.venv\Scripts\python.exe scripts/evaluate_anomaly.py

# Score a validation row or synthetic raw TRANSFER transaction
.\.venv\Scripts\python.exe scripts/score_anomaly.py --row-index 0
.\.venv\Scripts\python.exe scripts/score_anomaly.py --raw-sample

# Run Module 5 unit, anti-leakage, and backend API tests
.\.venv\Scripts\python.exe -m pytest tests/anomaly/test_anomaly_pipeline.py backend/tests/test_anomaly_api.py -v
```

---

## 6. Beginner-Friendly Concepts, 10 Interview Q&As & Two-Minute Pitch

### Core Concepts Explained Simply
- **Unsupervised Anomaly Detection:** Finding unusual behavior ("things that look rare or unlike normal patterns") *without* looking at fraud labels (`isFraud`) during training. Great for catching brand-new attack patterns, but "unusual" does not always mean "criminal" (e.g., a legitimate corporate payroll run is unusual too).
- **Isolation Forest:** Imagine picking random features and random split values to isolate data points in a tree. Weird outliers sit far away from the crowd and get isolated in **very few splits** (short path length), while normal transactions take many splits to separate.
- **Local Outlier Factor (LOF, `novelty=True`):** Measures how dense a transaction's neighborhood of `25` nearest neighbors is compared to those neighbors' own neighborhoods. `novelty=True` freezes the training reference map so unseen transactions can be scored safely; requires feature scaling so large dollar amounts don't dwarf small ratios.
- **Statistical Baseline (Z-score, MAD, IQR):** Transparent math rules: standard Z-score (`|x - mean| / std`), robust Modified Z-score using Median Absolute Deviation (`|x - median| / (1.4826 * MAD)`), and IQR fences (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`).
- **Score Normalization (`0–100`):** Converts arbitrary negative/positive raw detector scores into an intuitive `0–100` abnormality index fitted *only on Training scores*. Crucially, `90/100` means "more unusual than ~99% of training points," **not** a `90%` chance of fraud.

### 10 Technical Interview Questions & Answers
1. **Why train anomaly detectors without fraud labels?** So they can detect previously unseen fraud tactics and zero-day behavioral shifts without assuming labels are complete or immediately available.
2. **Why is `90/100` anomaly score NOT a `90%` probability of fraud?** Anomaly scores reflect density or isolation path length relative to training data, without Bayesian prior calibration against actual fraud prevalence (`0.077%`).
3. **Why did `IsolationForest` perform dramatically better on `Group B` (`23` features, `PR-AUC 0.0451`) than `Group D` (`113` features, `PR-AUC 0.0029`)?** Random subspace splits suffer from the curse of dimensionality: `90` sparse cold-start/rolling features dilute splits along key amount/balance/time dimensions.
4. **Why pass `novelty=True` to `LocalOutlierFactor` and subsample training to `15,000` rows?** Default `LOF` cannot score unseen validation/test points; `novelty=True` enables inference, and capping fit points avoids quadratic `O(N^2)` distance explosions on CPU.
5. **Why did `LOF` require scaled features while `Isolation Forest` did not?** LOF relies on Euclidean distances across `25` nearest neighbors, so unscaled millions-of-dollar amounts would completely dominate `[0, 1]` flags; Isolation Forest uses axis-aligned splits invariant to monotonic scaling.
6. **How did you guarantee zero-variance features don't crash the statistical baseline?** Features with `std <= 1e-9` or `MAD <= 1e-9` are masked to zero contribution rather than dividing by zero (`NaN`/`Inf`).
7. **Why separate `isolation_forest_genuine_novelty_v1` from the unsupervised candidate pool?** Filtering `y_train == 0` uses fraud labels to define normality (semi-supervised novelty detection), so comparing it honestly requires tagging it `label_assisted_novelty=True`.
8. **Why can evaluating unsupervised anomaly detectors solely on fraud precision look misleadingly low?** Fraud is only a tiny subset of unusual behavior; genuine outliers (rare merchants, large legitimate transfers) legitimately trigger anomaly detectors.
9. **What did the M4 vs M5 overlap experiment prove on PaySim?** M4 already caught `12/12` test frauds (`PR-AUC 0.994`), while M5 at the `99.5` budget cutoff caught `0` extra frauds and added `133` FPs—showing blind union alerts would hurt precision here.
10. **How does `AnomalyDetectorPredictor` prevent train-serving skew and tampering?** It enforces `FORBIDDEN_INPUT_COLUMNS` rejection, exact feature ordering, training-fitted `ScoreNormalizer` bounds inside `detector.joblib`, SHA-256 checksum verification, and routes raw inputs through Module 3's causal pipeline.

### Two-Minute Module 5 Project Explanation
> "After building our supervised fraud models in Module 4, I built an unsupervised anomaly detection engine in Module 5 to measure behavioral unusualness without relying on fraud labels during fitting. I trained and compared three complementary detectors on `182,111` chronological PaySim training transactions: Isolation Forest as our primary random-partitioning detector, a `15,000`-row scaled Local Outlier Factor (`novelty=True`) neighborhood model, and a transparent statistical baseline combining Z-scores, MAD modified Z-scores, IQR fences, and velocity deviations with zero-variance guards. Every raw score was oriented so higher equals more anomalous and normalized onto a training-fitted `0–100` index—explicitly separated from fraud probability.
>
> Evaluating honestly against Module 4 revealed two great engineering lessons: first, on `113` sparse high-dimensional features, Isolation Forest achieved strong global ranking (`0.857` test ROC-AUC, fraud median `62.0` vs genuine `21.0`), yet flagged `0` additional test frauds beyond our supervised model at a `1%` alert budget (`+133` FPs)—proving anomaly detection shouldn't be blindly OR-gated over a high-recall classifier. Second, our feature-group ablation proved compact `23`-feature `Group B` boosted Isolation Forest PR-AUC over 15x (`0.0451` vs `0.0029`) by avoiding sparse high-dimensional split dilution. All metrics, score histograms, overlap breakdowns, and synthetic stress tests are served through read-only FastAPI endpoints to our React dashboard."
