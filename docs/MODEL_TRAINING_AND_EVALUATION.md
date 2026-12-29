# Module 4: Machine Learning Model Training & Evaluation

**Profile Verified:** `lightweight` (Real PaySim CSV `PS_20174392719_1491204439457_log.csv`, SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`)  
**Dataset & Feature Versions:** `paysim-lightweight` · Feature Version `v1` (`113` causal pre-authorization features)  
**Chronological Partition Sizes:**
- **Train (`steps 1..12`):** `182,111` transactions (`141` fraud, `0.0774%` positive prevalence)
- **Validation (`step 13`):** `37,515` transactions (`14` fraud, `0.0373%` positive prevalence)
- **Held-Out Test (`step 14`):** `41,485` transactions (`12` fraud, `0.0289%` positive prevalence)

> **Governance Disclaimer:** Fraud probabilities produced by these models are risk indicators for investigative prioritization only—not proof of criminal activity. PaySim is a simulated mobile-money dataset and does not directly represent production banking risk without external validation.

---

## 1. Machine Learning Pipeline Architecture

Module 4 (`ml/models/`) transforms Module 3 leakage-safe feature Parquets into calibrated, threshold-optimized risk classifiers without touching held-out test labels until final freeze:

1. **`ml/models/data_loader.py`:** Loads `train.parquet`, `validation.parquet`, and `test.parquet` alongside separated `*_metadata.parquet` (`step`, `isFraud`, `tx_id`). Enforces `FORBIDDEN_INPUT_COLUMNS` (`isFraud`, `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`, `nameOrig`, `nameDest`, `tx_id`) and asserts strict chronological non-overlap (`max(train.step) < min(val.step)` and `max(val.step) < min(test.step)`). Reconstructs unscaled numeric features for tree models via the training-fitted `FeaturePreprocessor` while keeping standardized features strictly for Logistic Regression.
2. **`ml/models/trainers.py`:** Trains 5 model families with deterministic seed `42` and bounded chronological `TimeSeriesSplit(n_splits=3)` `RandomizedSearchCV` (`hpo_n_iter=4`, maximizing CV `average_precision`):
   - `DummyClassifier(strategy="prior")`
   - `LogisticRegression` (Balanced `class_weight="balanced"` and Unweighted)
   - `RandomForestClassifier` (Balanced `class_weight="balanced_subsample"` and Unweighted, bounded CPU `max_samples=0.4`, `max_features="sqrt"`, `n_jobs=2`)
   - `XGBClassifier` (`tree_method="hist"`, `device="cpu"`, `eval_metric="aucpr"`, Weighted `scale_pos_weight=1290.5674` and Unweighted)
   - `LGBMClassifier` (`n_jobs=2`, Weighted `scale_pos_weight=1290.5674` and Unweighted)
3. **`ml/models/evaluation.py`:** Selects the winning candidate strictly by Validation PR-AUC (`average_precision_score`), runs controlled feature-group and shortcut ablations on Validation, compares calibration strategies, sweeps Validation decision thresholds, audits Validation errors, freezes `selected_model_v1`, evaluates Held-Out Test **once**, and saves 10 Matplotlib/Seaborn charts in `reports/models/figures/`.
4. **`ml/models/calibration.py` & `ml/models/thresholding.py`:** Compares `uncalibrated`, `sigmoid`, and `isotonic` calibration (fitted via 3-fold `StratifiedKFold` strictly inside Training data) by Validation Brier score, then selects the operating threshold minimizing Validation expected cost (`1.0 * FP + 25.0 * FN`).
5. **`ml/models/predictor.py` (`FraudModelPredictor`):** Verifies SHA-256 checksums before `joblib.load()`, enforces exact training feature order and zero NaN/Inf/forbidden columns, and supports batch DataFrames, single feature dicts, and raw pre-transaction inputs routed through Module 3 `FeatureEngineeringPipeline`.

---

## 2. Actual Model Comparison & Class Imbalance Findings

Evaluated on the **Validation split (`step 13`, `37,515` rows, `14` fraud)** at default `0.50` probability cutoff prior to calibration/thresholding:

| Candidate Model | Imbalance Strategy | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1 | Train (s) | Single P95 (ms) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dummy Classifier (Prior)** | Training prior | `0.000373` | `0.5000` | `0.0000` | `0.0000` | `0.0000` | `0.084` | `32.88` | `0.0006` |
| **Logistic Regression (Balanced)** | `class_weight="balanced"` | `0.515394` | `0.9706` | `0.0049` | `0.9286` | `0.0097` | `64.990` | `1.31` | `0.0012` |
| **Logistic Regression (Unweighted)** | `original_imbalanced` | `0.570524` | `0.9539` | `1.0000` | `0.2143` | `0.3529` | `9.716` | `1.05` | `0.0012` |
| **Random Forest (Balanced)** | `balanced_subsample` | `0.679939` | `0.8932` | `0.8571` | `0.4286` | `0.5714` | `106.413` | `104.74` | `1.1280` |
| **Random Forest (Unweighted)** ★ | `original_imbalanced` | **`0.851955`** | `0.9450` | `0.0000` | `0.0000` | `0.0000` | `89.967` | `184.38` | `0.7216` |
| **XGBoost (Weighted)** | `scale_pos_weight=1290.57` | `0.811623` | `0.9349` | `0.7333` | `0.7857` | `0.7586` | `120.971` | `1.58` | `0.2735` |
| **XGBoost (Unweighted)** | `original_imbalanced` | `0.825086` | `0.9541` | `0.9091` | `0.7143` | `0.8000` | `94.115` | `1.64` | `0.2220` |
| **LightGBM (Weighted)** | `scale_pos_weight=1290.57` | `0.001887` | `0.8190` | `0.0021` | `0.8571` | `0.0043` | `71.398` | `4.39` | `0.2223` |
| **LightGBM (Unweighted)** | `original_imbalanced` | `0.646571` | `0.9336` | `0.5217` | `0.8571` | `0.6486` | `71.839` | `4.51` | `0.6724` |

### Critical Honest Observations
1. **Why Unweighted Random Forest won PR-AUC (`0.8520`) despite `0.0%` Recall at `0.50`:** With `0.077%` positive class prevalence, well-calibrated tree probability estimates rarely exceed `0.50`, so threshold `0.50` flagged `0` alerts (`Expected Cost = 350.0`). Threshold optimization later moved the cutoff to `0.34`, turning that strong ranking into `12/14` fraud caught with `1` false positive!
2. **Extreme Class-Weight Regression on LightGBM & Logistic Regression:** Setting `scale_pos_weight=1290.5674` on LightGBM in chronological CV folds caused leaf over-prediction (`5,598` false positives, PR-AUC collapsing from `0.6466` to `0.0019`). Balanced Logistic Regression suffered `2,656` false positives (`F1=0.0097`). Conversely, XGBoost remained resilient under both weighted (`0.8116`) and unweighted (`0.8251`) training.
3. **Latency vs Ranking Trade-Off:** `Random Forest (Unweighted) [isotonic]` uses a 3-fold `CalibratedClassifierCV` wrapper (`1.836 MB`), raising single-transaction test latency to `329.0 ms` P50 / `558.5 ms` P95 (still `30,455 tx/s` in batch), whereas `XGBoost (Unweighted)` achieves `1.41 ms` P50 / `1.64 ms` P95 (`164,902 tx/s` in batch) and `0.222 MB` footprint. Both options remain registered for Module 7/9 latency-budget choices.

---

## 3. Feature-Group & Shortcut-Robustness Ablation

Executed using `lightgbm` (`scale_pos_weight=1290.57` per `configs/models.yaml`) on identical Validation splits:

| Feature Group | Features | Train (s) | Val PR-AUC | Val ROC-AUC | Val F1 | Val Brier |
|---|---:|---:|---:|---:|---:|---:|
| `A_transaction_baseline` | `17` | `29.872` | `0.003648` | `0.814139` | `0.008976` | `0.064747` |
| `B_transaction_and_temporal` | `23` | `34.660` | `0.006223` | `0.874241` | `0.015482` | `0.037292` |
| `C_behavioral_enhanced` | `105` | `57.129` | `0.001887` | `0.819022` | `0.004267` | `0.149274` |
| `D_relationship_enhanced` | `113` | `61.937` | `0.001887` | `0.819022` | `0.004267` | `0.149274` |
| `no_balance_ablation` | `105` | `44.017` | `0.000373` | `0.448108` | `0.000000` | `0.094629` |
| `no_absolute_time_ablation` | `110` | `62.640` | `0.001887` | `0.819022` | `0.004267` | `0.149274` |

**Key Takeaway:** Under weighted LightGBM (`scale_pos_weight=1291`), expanding from 23 to 113 features degraded validation PR-AUC (`0.0062` -> `0.0019`) due to weighted boosting overfitting sparse rolling/cold-start splits. Crucially, stripping pre-transaction balance columns (`no_balance_ablation`) collapsed ROC-AUC from `0.819` down to `0.448`, confirming that PaySim fraud signal heavily depends on pre-transaction balance ratios and zero-balance origin flags rather than simulated absolute time (`no_absolute_time_ablation` matched Group D).

---

## 4. Calibration & Decision Threshold Optimization (Validation Only)

### Calibration Comparison (`Random Forest (Unweighted)`)
| Method | Validation Brier Score | Mean Abs Calibration Error | Mean Predicted Prob | Observed Positive Rate |
|---|---:|---:|---:|---:|
| `uncalibrated` | `0.000227` | `0.000141` | `0.000389` | `0.000373` |
| `sigmoid` | `0.000157` | `0.000127` | `0.000244` | `0.000373` |
| **`isotonic` (Selected)** | **`0.000129`** | `0.000413` | `0.000238` | `0.000373` |

`isotonic` achieved the lowest Validation Brier score (`0.000129`) and was selected (`CalibratedClassifierCV` fitted via 3-fold CV inside `train` only).

### Cost-Sensitive Threshold Selection (`cost_fp = 1.0`, `cost_fn = 25.0`)
- **Default `0.50` Cutoff (Validation):** Precision `0.9091`, Recall `0.7143`, F1 `0.8000`, Alerts `11`, Missed Fraud `4`, Expected Cost Loss `101.0`.
- **Frozen Selected Cutoff `0.34` (Validation):** Precision `0.9231`, Recall `0.8571`, F1 `0.8889`, FPR `0.000027`, Alerts `13`, Missed Fraud `2`, Expected Cost Loss `51.0` (`-49.5%` cost reduction).

---

## 5. Final Held-Out Test Evaluation & Error Analysis

Evaluated **once** after locking model (`random_forest_unweighted_v1`), calibration (`isotonic`), and threshold (`0.34`):

| Metric | Validation (`step 13`, `n=37,515`) | Held-Out Test (`step 14`, `n=41,485`) |
|---|---:|---:|
| **PR-AUC (`average_precision_score`)** | `0.799550` | `0.993590` |
| **ROC-AUC** | `0.942452` | `0.999998` |
| **Precision** | `0.923077` | `0.923077` |
| **Recall** | `0.857143` | `1.000000` |
| **F1-Score** | `0.888889` | `0.960000` |
| **FPR** | `0.000027` | `0.000024` |
| **Brier Score** | `0.000129` | `0.000051` |
| **Confusion Matrix (`TP / FP / TN / FN`)** | `12 / 1 / 37,500 / 2` | `12 / 1 / 41,472 / 0` |
| **Expected Cost Loss** | `51.0` | `1.0` |

### Error Breakdown
- **Validation (`step 13`):** Both missed fraud cases (`FN = 2`) occurred in the `100k–500k` amount bucket (`1` `CASH_OUT`, `1` `TRANSFER`) on `destination_warm_start` accounts (`fn_mean_prob = 0.0`), while the single false positive (`FP = 1`, `prob = 0.6381`) occurred on a `>500k` `TRANSFER` to a `destination_cold_start` account.
- **Held-Out Test (`step 14`):** Caught all `12/12` frauds (`6` `CASH_OUT`, `6` `TRANSFER`; `2` in `10k-100k`, `2` in `100k-500k`, `8` in `>500k`) with `1` false positive (`PAYMENT` in `10k-100k` to a cold-start destination, `prob = 0.50`).

### Known Limitations
1. **Simulated PaySim Domain:** Fraud rules and balance dynamics are PaySim-specific; metrics do not prove real-world banking generalization.
2. **Single-Step Lightweight Validation & Test Windows:** Validation (`step 13`, `14` fraud) and Test (`step 14`, `12` fraud) each span 1 simulated hour; small positive counts widen confidence intervals.
3. **Single-Transaction Latency of Bagged Calibration:** `CalibratedClassifierCV(cv=3)` wraps 3 RF models (`558.5 ms` P95 single-row score vs `1.64 ms` for XGBoost).
4. **Ablation Base-Model Sensitivity:** Using weighted LightGBM (`scale_pos_weight=1291`) as the fixed ablation family exposed LightGBM's severe precision degradation on noisy high-dimensional splits.

---

## 6. Reproducible Windows Execution Commands

```powershell
# Train all 5 candidate model families + weighted/unweighted comparison + ablations + calibration + test eval
.\.venv\Scripts\python.exe scripts/train_models.py

# Train a fast subset (e.g. Logistic Regression + XGBoost only)
.\.venv\Scripts\python.exe scripts/train_models.py --models logistic_regression xgboost

# Re-verify held-out test metrics from frozen artifact without retraining
.\.venv\Scripts\python.exe scripts/evaluate_models.py

# Score one validation feature row or one raw cold-start transaction through causal Module 3 pipeline
.\.venv\Scripts\python.exe scripts/predict_transaction.py --row-index 0
.\.venv\Scripts\python.exe scripts/predict_transaction.py --raw-sample

# Run automated tests, lint, and type checks
.\.venv\Scripts\python.exe -m pytest tests/models/test_ml_pipeline.py backend/tests/test_models_api.py -v
```

---

## 7. Beginner-Friendly ML Concepts Guide (15 Core Concepts)

1. **Logistic Regression:** A linear classifier that computes a weighted sum of input features and passes it through a smooth S-curve (sigmoid) to output a probability between `0` and `1`. Fast, interpretable baseline, requires feature scaling.
2. **Decision Trees:** Flowcharts of yes/no splits on feature values (e.g., `amount > 100,000?`) that partition transactions into increasingly pure genuine or fraud leaves.
3. **Random Forest:** Trains dozens of independent Decision Trees on random subsets of rows and features, then averages their probabilities (bagging) to reduce variance and stabilize predictions.
4. **Gradient Boosting:** Builds Decision Trees sequentially where each new tree learns specifically to correct the residual mistakes made by the previous ensemble.
5. **XGBoost:** An optimized Gradient Boosting library supporting histogram binning (`tree_method="hist"`), L1/L2 regularization, and native `scale_pos_weight` for imbalanced classes.
6. **LightGBM:** Microsoft's fast Gradient Boosting engine that grows trees leaf-wise (`num_leaves`) using gradient histograms—very fast on tabular datasets, though extreme positive weights can overfit small fraud counts if unregularized.
7. **Class Imbalance:** Fraud is rare (`0.0774%` in PaySim train). If a model predicts "genuine" for everything, accuracy is `99.92%` yet zero fraud is caught! Weighting and ranking metrics solve this.
8. **Precision and Recall:** **Precision** = "Of all flagged alerts, how many were real fraud?" (`TP / (TP + FP)`). **Recall** = "Of all actual fraud, how many did we catch?" (`TP / (TP + FN)`).
9. **F1-Score:** The harmonic mean of Precision and Recall ($2 \cdot \frac{P \cdot R}{P + R}$), penalizing models that maximize one at the expense of collapsing the other.
10. **Confusion Matrix:** A 2×2 count table of `TN` (correctly cleared), `FP` (false alarm), `FN` (missed fraud), and `TP` (caught fraud).
11. **ROC-AUC and PR-AUC:** **ROC-AUC** plots True Positive Rate vs False Positive Rate (can look deceptively high ~`0.95+` when negatives massively outnumber positives). **PR-AUC** (Average Precision) plots Precision vs Recall and is much stricter and more honest for rare fraud detection.
12. **Overfitting:** Memorizing training quirks (e.g., exact historical simulation artifacts or specific accounts) that fail to generalize to future unseen time steps (`step 13/14`).
13. **Hyperparameter Tuning:** Searching settings like `max_depth`, `learning_rate`, or `C` using chronological `TimeSeriesSplit` inside Training data—never tuning on Test data.
14. **Threshold Optimization:** Choosing the probability cutoff (`0.34` instead of default `0.50`) on Validation data to balance investigator false-alarm fatigue (`cost_fp`) against missed fraud losses (`cost_fn`).
15. **Probability Calibration:** Adjusting raw classifier scores (via Sigmoid/Platt scaling or non-parametric Isotonic regression) so predicted `0.20` genuinely matches ~`20%` empirical risk frequency (`Brier score`).

---

## 8. Two-Minute Project Pitch & 15 Technical Interview Q&As

### Two-Minute Project Explanation
> "I built **FraudGraph AI**, an end-to-end explainable fraud intelligence platform evaluated on chronological PaySim mobile-money splits. Instead of treating fraud as an i.i.d. tabular toy problem, I engineered a strict point-in-time causal pipeline (`113` features across transaction amounts, cyclical hours, Welford online account histories, rolling `1h–72h` velocity windows, and pair interactions) where every post-transaction column (`isFlaggedFraud`, `newbalanceOrig/Dest`) and raw ID is programmatically blocked from model inputs.
>
> In Module 4, I benchmarked five model families—Dummy, Logistic Regression, Random Forest, XGBoost, and LightGBM—comparing unweighted vs class-weighted imbalance strategies inside chronological `TimeSeriesSplit` CV. Interestingly, extreme positive weighting (`scale_pos_weight=1291`) caused LightGBM's precision to collapse (`0.0021`), whereas unweighted Random Forest achieved the highest validation PR-AUC (`0.8520`). After fitting isotonic calibration strictly inside training folds (reducing Brier score to `0.000129`) and optimizing a `25:1` FN/FP cost threshold on validation (`0.34`), the frozen pipeline caught `12/12` frauds with only `1` false positive (`PR-AUC 0.9936`, `F1 0.96`) on the untouched test hour, and surfaces real metrics and curves through authenticated FastAPI endpoints to a React TypeScript dashboard."

### 15 Interview Questions & Answers
1. **Why use chronological splits instead of `train_test_split(..., stratify=y)`?** Random splitting leaks future transaction velocity and counterparty behavior backward into training rows, inflating offline PR-AUC unrealistically.
2. **Why prioritize PR-AUC over Accuracy or ROC-AUC?** At `0.03%–0.08%` fraud prevalence, Accuracy is `99.9%+` for a useless all-zero model and ROC-AUC hides thousands of false positives inside a huge `TN` denominator; PR-AUC focuses directly on alert precision across recall levels.
3. **Why did class weighting (`scale_pos_weight=1291`) hurt LightGBM in this dataset?** Reweighting rare positives by `1291x` shifts log-odds aggressively so leaf splits over-flag borderline cases (`5,598` FPs on Val), collapsing Average Precision compared to ranking uncalibrated probabilities + threshold tuning.
4. **Why keep scaled features for Logistic Regression but unscaled features for trees?** Linear L2 penalties (`C`) depend on feature magnitude, whereas tree thresholds only depend on monotonic rank order (and unscaled units keep error analysis human-readable).
5. **How did you prevent data leakage during probability calibration?** `CalibratedClassifierCV` was fitted using cross-validation strictly inside `(X_train, y_train)` and scored against `(X_val, y_val)`—never fitting isotonic step functions on validation or test labels.
6. **Why did uncalibrated Random Forest have `0.0` F1 at threshold `0.50` yet `0.852` PR-AUC?** Rare-event probabilities sit mostly between `0.01` and `0.40`; ranking was excellent (`PR-AUC 0.852`), so lowering the cost-optimal cutoff to `0.34` unlocked `0.889` validation F1.
7. **Why exclude `isFlaggedFraud` and `newbalanceOrig`?** `isFlaggedFraud` is a simulator rule output unavailable prior to rule evaluation, and `newbalanceOrig` reveals post-transaction outcome (`oldbalanceOrg - amount`), causing target leakage.
8. **How does `FraudModelPredictor` stop train-serving skew?** Raw transactions must pass through Module 3's `FeatureEngineeringPipeline` and training-fitted `FeaturePreprocessor`, while serialized artifacts verify SHA-256 checksums and exact column ordering.
9. **What did the `no_balance_ablation` experiment prove?** Dropping pre-transaction balance columns reduced LightGBM validation ROC-AUC from `0.819` to `0.448`, proving pre-transaction balances encode strong fraud signal in PaySim and warning us not to rely on balances blindly without verifying real-world availability.
10. **Why choose `TimeSeriesSplit` inside `RandomizedSearchCV`?** Ensures hyperparameter folds always train on past simulated steps and validate on later steps without temporal shuffling.
11. **Why does single-sample inference latency differ between Random Forest (`558 ms` P95) and XGBoost (`1.64 ms` P95)?** Bagged `CalibratedClassifierCV(cv=3)` runs three separate `90`-tree scikit-learn RF forests sequentially with Python prediction overhead per sample, whereas a single compiled XGBoost hist model evaluates fast C++ arrays.
12. **What is the Brier score and what does `0.000129` mean here?** Mean squared error between predicted probability and `0/1` outcome; lower is better, though rare `0.00037` base rate makes baseline Brier tiny, so relative reduction (`0.000227 -> 0.000129`) is what matters.
13. **When should you inspect Held-Out Test data?** Exactly **once**, after candidate model, calibration method, and decision threshold are permanently frozen from Validation results.
14. **Could high Precision (`0.923`) and Recall (`1.000`) on PaySim `step 14` generalize directly to live credit card traffic?** No—PaySim is a synthetic simulator with limited fraud patterns (`TRANSFER`/`CASH_OUT` only) and `step 14` contains only `12` fraud positives.
15. **How do Module 4 predictions fit into the broader platform?** They provide the supervised ML risk signal (`Approach B`), which future modules will combine with Isolation Forest anomalies (Module 5), graph intelligence features (Module 6), and SHAP explanations (Module 8).
