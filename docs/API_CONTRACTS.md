# API Contracts: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Base URL:** `/api/v1`  
**Last Updated:** 2026-12-16

---

## 1. API Conventions

- **Authentication:** `Authorization: Bearer <jwt_access_token>` (except `/health`, `/auth/login`, `/auth/refresh`).
- **Idempotency:** Transaction ingestion endpoints require `idempotency_key` (body field or `Idempotency-Key` header). Re-submitting an existing key returns HTTP `200` with `deduplicated: true` and the original `risk_assessment` rather than creating duplicate records.
- **Pagination:** Standard query params `limit` (default `50`, max `500`) and `offset` (default `0`), returning `{ items: [...], total: int, limit: int, offset: int }`.
- **Rate Limiting:** Token-bucket / sliding-window headers `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`; HTTP `429 Too Many Requests` when exceeded.
- **Standard Error Envelope:**
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Transaction amount must be non-negative.",
    "details": [{"field": "amount", "issue": "must be >= 0"}],
    "request_id": "req_01J..."
  }
}
```
- **Governance Metadata:** Every risk response includes `disclaimer: "Risk indicator for investigative triage only; not proof of criminal activity."`, `model_version`, `is_replay`, and `is_synthetic`.

---

## 2. Role-Based Access Control (RBAC) Matrix

| Role | Capabilities |
|---|---|
| `analyst` | View overview, transactions, alerts, accounts, graphs, SHAP explanations; create/update assigned case notes; submit alert triage (`in_review`) for review. |
| `lead_investigator` | All `analyst` permissions + approve final `cases` dispositions (`confirmed_suspicious`, `false_positive`, `escalated`), reassign alerts/cases. |
| `ml_engineer` | View/run model training, benchmarks, drift reports, Champion–Challenger evaluations, promote/rollback models; read transactions & SHAP lab. |
| `auditor` | Read-only access to all dashboards, cases, benchmark results, model registry, and full `audit-logs`. |
| `admin` | Full system access: user management, RBAC role updates, replay control, threshold/system settings, all endpoints. |

---

## 3. Endpoint Reference

### 3.1 System & Health
| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness check (`status: ok`). |
| `GET` | `/health/ready` | Public | Readiness check (DB connectivity, active model loaded, GraphStore status). |
| `GET` | `/system/profile` | Auth | Active execution profile (`lightweight` vs `advanced`), DB dialect, graph backend, MLflow status. |

### 3.2 Authentication & Users
| Method | Path | Role | Description |
|---|---|---|---|
| `POST` | `/auth/login` | Public | Authenticate with username/password; returns `access_token`, `refresh_token`, user profile. |
| `POST` | `/auth/refresh` | Public | Exchange valid refresh token for new access token. |
| `POST` | `/auth/logout` | Auth | Revoke refresh token and log audit event. |
| `GET` | `/auth/me` | Auth | Return current user profile and permissions. |
| `GET` | `/users` | `admin` | List platform users. |
| `POST` | `/users` | `admin` | Create user with assigned role. |
| `PATCH` | `/users/{user_id}` | `admin` | Update role or `is_active` status (audited). |

### 3.2A Dataset Intelligence & Artifacts (Read-Only, Module 2)
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/datasets/status` | Auth | Processing state, dataset provenance, checksum, profile, and available artifact flags. |
| `GET` | `/datasets/summary` | Auth | Generated EDA overview, class imbalance, amount stats, and initial graph exploration summary. |
| `GET` | `/datasets/quality` | Auth | Data quality validation counts, missing/duplicate findings, and simulator balance observations. |
| `GET` | `/datasets/transaction-types` | Auth | Per-type transaction counts, amounts, fraud counts, and within-type fraud rates. |
| `GET` | `/datasets/temporal-analysis` | Auth | Hourly simulated `step` volume, fraud frequency, fraud rate, and type trend series. |
| `GET` | `/datasets/splits` | Auth | Chronological train/validation/test split boundaries, record counts, and fraud distribution. |

### 3.2B Feature Intelligence & Artifacts (Read-Only, Module 3)
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/features/status` | Auth | Feature generation status, version, row/feature counts, and artifact availability. |
| `GET` | `/features/summary` | Auth | Feature count, category breakdown, preprocessing version, and profile. |
| `GET` | `/features/registry` | Auth | Full versioned feature dictionary with formulas, windows, and leakage risk. |
| `GET` | `/features/groups` | Auth | Ablation feature groups (`A`–`E` reserved) and simulator-robustness variants. |
| `GET` | `/features/quality` | Auth | Training-partition feature quality diagnostics and cold-start statistics. |
| `GET` | `/features/benchmarks` | Auth | Measured offline/online feature-generation duration, throughput, and memory metrics. |

### 3.2b Model Intelligence & Evaluation (Module 4 — Implemented)
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/models/status` | Auth | Training status, selected candidate ID, and Module 4 artifact availability. |
| `GET` | `/models/versions` | Auth | Registered candidate model versions and frozen selected model metadata. |
| `GET` | `/models/metrics` | Auth | Selected model validation/test metrics and candidate summary list. |
| `GET` | `/models/comparison` | Auth | Candidate model comparison table plus validation and test PR/ROC curve samples. |
| `GET` | `/models/evaluation` | Auth | Calibration reliability report and validation/test error breakdowns. |
| `GET` | `/models/threshold-analysis` | Auth | Validation cost-sensitive threshold sweep and frozen decision cutoff. |
| `GET` | `/models/ablation` | Auth | Controlled feature-group (`A`–`D`) and shortcut-robustness ablation metrics. |
| `GET` | `/models/benchmarks` | Auth | Measured training duration, artifact footprint, and inference P50/P95/P99 latency. |

### 3.2c Unsupervised Anomaly Intelligence (Module 5 — Implemented)
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/anomaly/status` | Auth | Anomaly detector training status, selected candidate ID, and artifact availability. |
| `GET` | `/anomaly/versions` | Auth | Registered anomaly detectors and frozen `selected_anomaly_v1` metadata. |
| `GET` | `/anomaly/summary` | Auth | Selected anomaly detector headline metrics, split sizes, and limitations. |
| `GET` | `/anomaly/comparison` | Auth | Detector comparison table, validation PR/ROC curves, and feature-group results. |
| `GET` | `/anomaly/distributions` | Auth | Normalized `(0–100)` anomaly score distributions for Validation and Held-Out Test. |
| `GET` | `/anomaly/threshold-analysis` | Auth | Training percentile, capacity-budget, and validation sweep threshold analysis. |
| `GET` | `/anomaly/supervised-comparison` | Auth | Supervised (M4) vs unsupervised (M5) overlap and incremental alert breakdown. |
| `GET` | `/anomaly/evaluation` | Auth | Type/step anomaly rates, synthetic novel behavior scenarios, and benchmarks. |

### 3.2d Temporal Graph Intelligence & Fraud Rings (Module 6 — Implemented)
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/graph/status` | Auth | Graph intelligence readiness, node/edge counts, and artifact availability. |
| `GET` | `/graph/summary` | Auth | MultiDiGraph counts, Feature Set E dimensionality, pattern/ring counts, and limitations. |
| `GET` | `/graph/investigate/{account_id}` | Auth | Bounded `1..3`-hop neighborhood, chronological multi-hop paths, and graph signal. |
| `GET` | `/graph/relationships/{account_id}` | Auth | Degree, flow volumes, centrality, and top direct counterparties for an account. |
| `GET` | `/graph/patterns` | Auth | Paginated structural pattern candidates (`fan_in`, `fan_out`, `circular_transfer`, etc.). |
| `GET` | `/graph/rings` | Auth | Paginated structural fraud ring candidates from SCCs and Louvain communities. |
| `GET` | `/graph/evidence/{tx_id}` | Auth | Causal graph feature vector and pattern references for a single transaction ID. |
| `GET` | `/graph/feature-registry` | Auth | Registry of Module 6 causal graph features (`v1_graph`). |
| `GET` | `/graph/model-comparison` | Auth | Controlled Experiment A–D XGBoost comparison isolating Feature Set E impact. |
| `GET` | `/graph/benchmarks` | Auth | Graph build, pattern scan, ML comparison, synthetic suite, and query latency. |

### 3.3 Transaction Ingestion & Replay Simulator
| Method | Path | Role | Description |
|---|---|---|---|
| `POST` | `/transactions/ingest` | `admin`, `ml_engineer` | Validate, deduplicate, extract point-in-time & graph features, score, and persist a single transaction. |
| `POST` | `/transactions/batch` | `admin`, `ml_engineer` | Batch ingest up to 1,000 chronologically ordered transactions with latency breakdown. |
| `POST` | `/replay/start` | `admin`, `ml_engineer` | Start historical replay session (`dataset_name`, `target_tps`, `batch_size`, `start_step`, `end_step`). |
| `POST` | `/replay/{session_id}/pause` | `admin`, `ml_engineer` | Pause active replay session. |
| `POST` | `/replay/{session_id}/resume` | `admin`, `ml_engineer` | Resume paused replay session. |
| `POST` | `/replay/{session_id}/stop` | `admin`, `ml_engineer` | Stop replay session cleanly. |
| `GET` | `/replay/status` | Auth | Current/recent replay sessions with throughput, duplicates skipped, P50/P95/P99 latency. |
| `GET` | `/replay/stream` | Auth | Server-Sent Events (SSE) stream of live replay scored transactions & telemetry. |

### 3.4 Transactions, Risk Assessments & Explainability
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/transactions` | Auth | Filterable paginated transactions (`risk_tier`, `tx_type`, `min_amount`, `max_amount`, `step_from`, `step_to`, `is_replay`, `account_key`). |
| `GET` | `/transactions/{tx_id}` | Auth | Full transaction record, point-in-time features, and latest `risk_assessment` breakdown. |
| `GET` | `/transactions/{tx_id}/explain` | Auth | SHAP base value, feature contributions, component breakdown, 2-hop graph subgraph, grounded narrative. |
| `POST` | `/explain/what-if` | `ml_engineer`, `analyst` | Interactive Explainability Lab endpoint: perturb feature values on a transaction and observe real model score & SHAP deltas (marked `is_simulation: true`). |
| `GET` | `/explain/global` | Auth | Global SHAP summary / mean `|SHAP|` importance for a specified `model_version_id`. |
| `GET` | `/transactions/{tx_id}/report` | Auth | Download investigation report (`format=json\|md\|pdf`) containing evidence, SHAP values, graph motifs, and governance disclaimer. |

### 3.5 Accounts & Graph Intelligence
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/accounts` | Auth | Paginated account risk directory (`min_risk_tier`, `account_type`, `search`). |
| `GET` | `/accounts/{account_id}/profile` | Auth | Historical velocity, balance behavior summary, centrality metrics, recent transactions, linked alerts/cases. |
| `GET` | `/accounts/{account_id}/network` | Auth | 1-hop or 2-hop Cytoscape.js graph payload (`nodes`, `edges`, `patterns`) strictly up to optional `as_of_step`. |
| `GET` | `/graph/explore` | Auth | Query subgraph by seed account(s), step window, min edge amount, max hops (`1..3`), and node cap. |
| `GET` | `/graph/patterns` | Auth | Detected suspicious structural patterns (bounded cycles, rapid pass-through chains, high fan-in mule hubs, bursts). |

### 3.6 Alerts & Case Management
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/alerts` | Auth | Prioritized alert queue filtered by `status`, `severity`, `assigned_to`, `risk_tier`. |
| `PATCH` | `/alerts/{alert_id}` | `analyst`, `lead_investigator`, `admin` | Acknowledge, assign, or move alert to `in_review`. |
| `GET` | `/cases` | Auth | List investigation cases with status, disposition, SLA age, linked alert count. |
| `POST` | `/cases` | `analyst`, `lead_investigator`, `admin` | Create new investigation case linked to one or more alerts. |
| `GET` | `/cases/{case_id}` | Auth | Case details, linked alerts/transactions, graph summary, and chronological notes. |
| `POST` | `/cases/{case_id}/notes` | `analyst`, `lead_investigator`, `admin` | Append investigator note (audited). |
| `POST` | `/cases/{case_id}/disposition` | `lead_investigator`, `admin` | Submit final human-reviewed disposition (`confirmed_suspicious`, `false_positive`, `escalated`, `insufficient_evidence`) with rationale. |
| `GET` | `/cases/{case_id}/export` | Auth | Download full case investigation dossier (`json` or `md`). |

### 3.7 Analytics, MLOps, Benchmarks & Governance
| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/analytics/overview` | Auth | Computed executive KPIs: volume, alert rate, risk tier distribution, case SLA, P95 latency, model champion info—100% database-derived. |
| `GET` | `/models` | Auth | List registered model versions (`champion`, `candidate`, `archived`, `rejected`) with MLflow metadata. |
| `GET` | `/models/compare` | Auth | Side-by-side comparison of selected model versions across PR-AUC, ROC-AUC, F1, FPR, Brier score, cost loss, latency. |
| `POST` | `/models/train` | `ml_engineer`, `admin` | Trigger training/retraining job (`dataset_name`, `algorithm`, `include_graph_features`, `optimize_hyperparams`). |
| `POST` | `/models/{version_id}/promote` | `ml_engineer`, `admin` | Run Champion–Challenger quality gates; promotes to Champion ONLY if all gates pass (or explicit override requires `admin` + reason, logged). |
| `POST` | `/models/{version_id}/rollback` | `ml_engineer`, `admin` | Atomically revert Champion pointer to a previously validated version (audited). |
| `GET` | `/benchmarks` | Auth | List executed benchmark runs (Approaches A, B, C, D on PaySim + Elliptic graph benchmarks). |
| `POST` | `/benchmarks/run` | `ml_engineer`, `admin` | Execute full reproducible benchmark suite on hold-out test split. |
| `GET` | `/drift/reports` | Auth | List Evidently drift reports & feature-level PSI/KS breakdown. |
| `POST` | `/drift/check` | `ml_engineer`, `admin` | Trigger drift evaluation comparing recent scored window vs reference baseline. |
| `GET` | `/retraining/triggers` | Auth | View/configure drift & schedule retraining trigger thresholds. |
| `PUT` | `/retraining/triggers` | `ml_engineer`, `admin` | Update drift PSI threshold / cadence (never enables auto-promote without gate). |
| `GET` | `/audit-logs` | `auditor`, `admin`, `lead_investigator` | Paginated, filterable immutable audit trail. |
| `GET` | `/settings` | Auth | Current risk weights, cost matrix ($C_{FP}, C_{FN}$), threshold bands, and profile settings. |
| `PUT` | `/settings/risk-scoring` | `admin`, `ml_engineer` | Update risk component weights / cost model parameters (audited). |

---

## 4. Dashboard-to-API Mapping (All 15 Pages)

| # | Dashboard Page | Primary Backend Endpoints Consumed |
|---|---|---|
| 1 | **Executive Overview** | `GET /analytics/overview`, `GET /replay/status`, `GET /models` |
| 2 | **Transaction Monitoring** | `GET /transactions`, `GET /replay/stream`, `POST /replay/start\|pause\|stop` |
| 3 | **Fraud Alerts** | `GET /alerts`, `PATCH /alerts/{id}`, `POST /cases` |
| 4 | **Transaction Details** | `GET /transactions/{id}`, `GET /transactions/{id}/explain`, `GET /transactions/{id}/report` |
| 5 | **Account Risk Profiles** | `GET /accounts`, `GET /accounts/{id}/profile`, `GET /accounts/{id}/network` |
| 6 | **Interactive Network Graph** | `GET /graph/explore`, `GET /graph/patterns`, `GET /accounts/{id}/network` |
| 7 | **Fraud Investigation Workspace** | `GET /alerts`, `GET /transactions/{id}/explain`, `GET /accounts/{id}/network`, `POST /cases/{id}/notes` |
| 8 | **Case Management** | `GET /cases`, `GET /cases/{id}`, `POST /cases/{id}/notes`, `POST /cases/{id}/disposition`, `GET /cases/{id}/export` |
| 9 | **Model Comparison** | `GET /models`, `GET /models/compare`, `POST /models/train` |
| 10 | **Explainability Laboratory** | `GET /explain/global`, `GET /transactions/{id}/explain`, `POST /explain/what-if` |
| 11 | **Model Monitoring** | `GET /analytics/overview`, `GET /models`, `GET /replay/status` (latency P50/P95/P99 & delayed-label performance) |
| 12 | **Data Drift Monitoring** | `GET /drift/reports`, `POST /drift/check`, `GET /retraining/triggers` |
| 13 | **Benchmark Results** | `GET /benchmarks`, `POST /benchmarks/run` |
| 14 | **Audit Logs** | `GET /audit-logs` |
| 15 | **User Settings** | `GET /auth/me`, `GET /settings`, `PUT /settings/risk-scoring`, `GET /system/profile`, `GET/POST/PATCH /users` |
