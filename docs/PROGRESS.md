# Project Progress Tracker: FraudGraph AI

**Current Phase:** Module 5 Complete & Verified on Real PaySim (`lightweight` profile) — Awaiting Explicit Approval for Module 6  
**Last Updated:** 2026-12-29

---

## 1. Module Status Matrix

| Module | Scope | Status | Tests Passed | Notes / Blockers |
|---|---|---|---|---|
| **M0** | Architecture & Planning Docs (10 files) | `Completed (Approved)` | N/A (Docs) | Approved prior to Module 1. |
| **M1** | Core Config, DB Schema & Alembic Migrations | `Completed (Verified Locally)` | `13/13` pytest, `5/5` vitest | PostgreSQL & Docker not verified locally (neither installed). |
| **M2** | Dataset Preparation, Validation, EDA & Splitting | `Completed (Real PaySim Lightweight)` | `7/7` M2 pytest (`5` pipeline + `2` API), `2/2` dataset vitest | Executed on real PaySim CSV (`261,111` rows, steps `1..14`, `167` fraud). |
| **M3** | Point-in-Time Feature Engineering Engine | `Completed (Real PaySim Lightweight)` | `7/7` M3 pytest (`5` unit/anti-leakage + `2` API), `2/2` feature vitest | `113` causal features generated (`410.312s`, `636.37 tx/s`, `1,911.67 MB` peak traced RAM). |
| **M4** | ML Model Training & Evaluation | `Completed (Real PaySim Lightweight)` | `7/7` M4 pytest (`5` pipeline + `2` API), `2/2` model vitest | `9` candidate runs across `5` model families; `random_forest_unweighted_v1` + `isotonic` selected (`Val PR-AUC=0.79955`, `Test PR-AUC=0.99359`, `Test F1=0.9600`). |
| **M5** | Unsupervised Anomaly Detection (`IF`, `LOF`, `Stat`) | `Completed (Real PaySim Lightweight)` | `6/6` M5 pytest (`4` pipeline + `2` API), `2/2` anomaly vitest | `isolation_forest_v1` selected (`Val PR-AUC=0.002802`, `Test ROC-AUC=0.857434`, `0` extra fraud caught beyond M4, `+133` extra FPs). |
| **M6–M10** | Graph Intelligence, Scoring Fusion, SHAP, MLOps, Packaging | `Not Started` | — | — |

---

## 2. Decision Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-16 | Keep PaySim and Elliptic strictly separated via dataset-specific adapters. | Incompatible entity semantics (account ledger vs. UTXO transaction DAG). |
| 2026-12-16 | Implement `NetworkXGraphStore` behind a `GraphStore` protocol with optional `Neo4jGraphStore`. | Satisfies Lightweight local execution without Docker/Neo4j. |
| 2026-12-28 | Align chronological split default to `70% / 15% / 15%` by complete `step` groups in `configs/data.yaml`. | Ensures strict step-boundary separation across Train/Val/Test. |
| 2026-12-28 | Use Welford online statistics + bounded `72h` rolling `deque` per account in `HistoricalState`. | Guarantees $O(1)$ incremental memory and exact offline-batch vs. sequential-replay parity. |
| 2026-12-28 | Store predictive `float32` feature Parquets separately from `*_metadata.parquet` (`tx_id`, `isFraud`, `nameOrig`, `nameDest`). | Prevents accidental target/identifier inclusion during Module 4 model training. |
| 2026-12-28 | Freeze `random_forest_unweighted_v1` + `isotonic` calibration + `0.34` validation cost threshold as `selected_model_v1`. | Achieved highest validation PR-AUC (`0.8520` raw / `0.7996` calibrated) without precision collapse caused by extreme `scale_pos_weight=1291` weighting on LightGBM/LR. |
| 2026-12-29 | Freeze `isolation_forest_v1` (`100` trees, `max_samples=2048`) + `99.5` normalized threshold as `selected_anomaly_v1`; tag genuine-only IF separately as `label_assisted_novelty=True`. | Delivered strongest purely unsupervised Validation PR-AUC (`0.002802`, ROC-AUC `0.839730`), while keeping label-assisted novelty isolated and reporting honest zero incremental TP (`+133` extra test FPs) vs M4. |

---

## 3. Module 3 Completion Log

- **Real PaySim Execution (`lightweight` profile):**
  - `.\.venv\Scripts\python.exe scripts/run_module2_pipeline.py --profile lightweight` → `261,111` rows (`steps 1..14`, `167` fraud), `train=182,111` (`141` fraud), `val=37,515` (`14` fraud), `test=41,485` (`12` fraud).
  - `.\.venv\Scripts\python.exe scripts/generate_features.py --profile lightweight` → `261,111` rows × `113` features in `410.312s` (`636.37 tx/s`, `1,911.67 MB` peak traced RAM).
  - `.\.venv\Scripts\python.exe scripts/validate_features.py` → `status: valid` (zero NaNs/Infs, zero forbidden columns).
  - `.\.venv\Scripts\python.exe scripts/benchmark_features.py --sample-rows 5000` → `4,388.81 tx/s` (`0.2279 ms` mean single-tx latency).
- **Automated Verification (Observed 2026-12-28):**
  - `.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests ml scripts tests` → `All checks passed!`
  - `.\.venv\Scripts\python.exe -m mypy backend/app ml` → `Success: no issues found in 66 source files`
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`27 passed, 13 warnings in 44.50s`**
  - Frontend (`frontend/`): `prettier --check`, `eslint` (`0` errors), `tsc --noEmit`, `vitest run` (**`9/9` passed**), `vite build` (`dist/assets/index-YFF10dZK.js 278.60 kB`) all passed.
- **Approval Status:** Stopped after Module 3; awaiting explicit approval before starting **Module 4**.

---

## 4. Module 4 Completion Log

- **Real PaySim Execution (`lightweight` profile, `train=182,111`, `val=37,515`, `test=41,485`, `113` causal features):**
  - `.\.venv\Scripts\python.exe scripts/train_models.py` → Trained `9` candidate runs across `5` model families (`dummy`, `logistic_regression`, `random_forest`, `xgboost`, `lightgbm`), ran `6` feature-group/shortcut ablations (`lightgbm`), fitted `sigmoid`/`isotonic` calibration strictly inside training CV, optimized `25:1` FN/FP cost threshold (`0.34`) on Validation, evaluated Held-Out Test **once**, and generated `10` Matplotlib/Seaborn plots in `1054.313s` (`399.04 MB` peak traced memory).
  - **Frozen Selected Artifact (`artifacts/models/selected_model_v1`):** `Random Forest (Unweighted) [isotonic]`, SHA-256 `f291f1e86ffc5f54771c086defba12c7326f18934856a2e80860bba7efa575e9`, threshold `0.34`, Validation PR-AUC `0.79955` (`12 TP, 1 FP, 2 FN`), Held-Out Test PR-AUC `0.99359`, ROC-AUC `0.999998`, Precision `0.9231`, Recall `1.0000`, F1 `0.9600` (`12 TP, 1 FP, 41,472 TN, 0 FN`).
  - `.\.venv\Scripts\python.exe scripts/evaluate_models.py` → Verified saved `selected_model_v1` metrics identically (`status: verified`).
  - `.\.venv\Scripts\python.exe scripts/predict_transaction.py --raw-sample` → Verified raw cold-start `TRANSFER` scoring through Module 3 pipeline (`fraud_probability: 0.6381`, `predicted_label: 1`).
- **Automated Verification (Observed 2026-12-28):**
  - `.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests ml scripts tests` → `All checks passed!`
  - `.\.venv\Scripts\python.exe -m mypy backend/app ml` → `Success: no issues found in 77 source files`
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`34 passed, 40 warnings in 155.29s`**
  - Frontend (`frontend/`): `prettier --check`, `eslint` (`0` errors), `tsc --noEmit`, `vitest run` (**`11/11` passed**), `vite build` (`dist/assets/index-D65VUoC1.js 297.27 kB`) all passed.
- **Approval Status:** Stopped after Module 4; awaiting explicit approval before starting **Module 5**.

---

## 5. Module 5 Completion Log

- **Real PaySim Execution (`lightweight` profile, `train=182,111`, `val=37,515`, `test=41,485`, `113` features):**
  - `.\.venv\Scripts\python.exe scripts/train_anomaly.py` → Trained `isolation_forest_v1`, `local_outlier_factor_v1` (`novelty=True`, `15,000`-row scaled sample), `statistical_baseline_v1` (`Z+MAD+IQR+Velocity`), plus `isolation_forest_genuine_novelty_v1` (`label_assisted_novelty=True`), compared `5` feature subsets (`Group B` achieved `0.045122` Val PR-AUC vs `0.002886` on `Group D`), evaluated training percentiles & `1%` alert capacity thresholds, computed M4 vs M5 overlap, ran `4` synthetic novel behavior scenarios (`is_synthetic=True`), and rendered `12` visualizations in `349.353s` (`1,667.08 MB` peak traced memory).
  - **Frozen Selected Artifact (`artifacts/anomaly/selected_anomaly_v1`):** `Isolation Forest (Unsupervised)`, SHA-256 `4102499e05364576268ccbdbb5131b21b47a2f6088752cccabb2817ff89d0ef1`, normalized threshold `99.5 / 100`, Validation PR-AUC `0.002802` / ROC-AUC `0.839730` (`101` alerts, `0.2692%`), Held-Out Test PR-AUC `0.002830` / ROC-AUC `0.857434` (`133` alerts, `0.3207%` FPR, `TP=0`, `FN=12`).
  - **M4 vs M5 Overlap (Held-Out Test):** Caught by Both `0`, Supervised Only `12`, Anomaly Only `0`, Missed by Both `0`, Extra Genuine FPs `+133` (`+0.3206%` alert volume).
  - `.\.venv\Scripts\python.exe scripts/evaluate_anomaly.py` and `.\.venv\Scripts\python.exe scripts/score_anomaly.py --raw-sample` → Verified identical frozen metrics and raw causal scoring (`45.2 / 100`, `4` behavioral indicators).
- **Automated Verification (Observed 2026-12-29):**
  - `.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests ml scripts tests` → `All checks passed!`
  - `.\.venv\Scripts\python.exe -m mypy backend/app ml` → `Success: no issues found in 87 source files`
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`40 passed, 46 warnings in 163.02s`**
  - Frontend (`frontend/`): `prettier --check`, `eslint` (`0` errors), `tsc --noEmit`, `vitest run` (**`13/13` passed** across `5` files), `vite build` (`dist/assets/index-CYSEZ_ji.js 315.67 kB`) all passed.
- **Approval Status:** Stopped after Module 5; awaiting explicit approval before starting **Module 6**.
