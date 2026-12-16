# Product Requirements Document (PRD): FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Executive Summary

**FraudGraph AI** is an explainable, graph-augmented financial fraud detection and risk intelligence platform. It combines supervised tabular machine learning, unsupervised anomaly detection, temporal graph analytics, SHAP-based explainability, simulated real-time transaction replay, an interactive fraud investigation workspace, and an automated MLOps control plane.

The platform is engineered as a production-inspired system with strict separation of concerns, reproducible experiments, leakage-free point-in-time feature pipelines, dual-profile execution (lightweight local vs. full Dockerized stack), and rigorous empirical benchmarking.

> **Governance Principle:** FraudGraph AI produces **risk indicators and supporting investigative evidence**, never definitive proof of criminal activity or automated punitive actions. Consequential fraud decisions always require human investigator review.

---

## 2. Objectives & Non-Goals

### 2.1 Core Objectives
1. **End-to-End Ingestion & Validation:** Validate, deduplicate, and idempotently ingest historical and simulated transactions with clear provenance tagging (`dataset_source`, `is_replay`, `is_synthetic`).
2. **Leakage-Free Feature & Graph Engineering:** Compute point-in-time behavioral, velocity, and network graph features strictly from historical data available prior to or at the transaction timestamp.
3. **Multi-Paradigm Risk Detection:** Train, calibrate, and benchmark Logistic Regression (baseline), Random Forest, XGBoost, LightGBM, and Isolation Forest, both with and without graph intelligence features.
4. **Cost-Aware Combined Risk Scoring:** Normalize and aggregate supervised ML probability, anomaly score, graph risk indicators, and behavioral deviations using thresholds optimized against an explicit False Positive (FP) vs. False Negative (FN) cost matrix.
5. **Actionable Explainability:** Generate global and transaction-level SHAP explanations, local network subgraphs, human-readable risk narratives grounded strictly in model outputs, and downloadable investigation reports.
6. **Simulated Real-Time Operations:** Replay historical datasets at configurable arrival rates while measuring end-to-end throughput and P50/P95/P99 inference latency.
7. **Investigation & Case Management UI:** Deliver a 15-page React/TypeScript risk intelligence dashboard backed exclusively by real API endpoints and genuine computed statistics.
8. **MLOps Lifecycle Governance:** Provide MLflow experiment tracking and registry, DVC dataset versioning, Evidently data drift monitoring, Prefect retraining orchestration, Champion–Challenger quality gates, and safe rollback.

### 2.2 Explicit Non-Goals
- **No Real Banking Integration:** FraudGraph AI will never connect to live payment rails, core banking systems, or real customer PII.
- **No Fabricated Metrics or Hardcoded Stats:** No mock KPI cards, simulated accuracy numbers, or placeholder chart data in production dashboards or benchmark reports.
- **No Auto-Deployment on Drift Alone:** Data drift alerts trigger evaluation/retraining workflows, never automatic model promotion without passing validation quality gates.
- **No Unnecessary Infrastructure:** No Kubernetes, GPU cluster requirements, or mandatory paid external APIs.

---

## 3. Target Personas

| Persona | Role & Goals | Primary Dashboard Surfaces |
|---|---|---|
| **Fraud Analyst / Investigator** | Reviews prioritized alerts, inspects transaction evidence & SHAP narratives, explores money-flow graphs, documents case dispositions. | Fraud Alerts, Transaction Details, Account Risk Profiles, Interactive Network Graph, Investigation Workspace, Case Management |
| **Senior Financial Crime Lead** | Monitors fraud risk trends, false-positive burden, SLA throughput, and case escalation outcomes; approves high-risk dispositions. | Executive Overview, Transaction Monitoring, Case Management, Audit Logs |
| **ML / Risk Engineer** | Trains and compares models (with/without graph features), tunes cost thresholds, inspects SHAP stability, manages drift and Champion–Challenger promotions. | Model Comparison, Explainability Lab, Model Monitoring, Data Drift Monitoring, Benchmark Results |
| **Platform Admin / Auditor** | Manages RBAC users, execution profiles, API rate limits, and reviews immutable security/MLOps audit trails. | Audit Logs, User Settings |

---

## 4. Functional Requirements

### 4.1 Core Platform Capabilities (Mapped to Requirements 1–12)

| ID | Capability | Key Functional Requirements |
|---|---|---|
| **FR-01** | **Transaction Ingestion & Validation** | Schema validation via Pydantic, deterministic idempotency keys, duplicate rejection/tracking, batch & single-event endpoints, explicit tagging of historical replay vs. synthetic stress events. |
| **FR-02** | **Dataset Management & Sampling** | Support **PaySim** (primary transaction dataset) and **Elliptic Bitcoin** (independent graph evaluation dataset) without merging incompatible schemas. Configurable chronological/stratified sampling for low-resource dev. |
| **FR-03** | **Point-in-Time Feature Engineering** | Causal, leakage-free computation of amount/type, rolling frequency/stats, inter-transaction time, velocity ratios, counterparty diversity, and historical account deviation z-scores. |
| **FR-04** | **Graph Intelligence Engine** | Directed, timestamped account-transaction graph (NetworkX primary; optional Neo4j adapter). Computes degree centrality, PageRank, connected components, community detection, bounded cycles, multi-hop neighborhoods, suspicious fan-in/fan-out/pass-through patterns, and temporal graph metrics. |
| **FR-05** | **ML Pipeline & Calibration** | Chronological train/val/test splits; training-only resampling/weighting; Logistic Regression, Random Forest, XGBoost, LightGBM, Isolation Forest; HPO; probability calibration; fixed seeds; serialized artifacts. |
| **FR-06** | **Combined Risk Scoring Engine** | Configurable normalization and weighted aggregation of calibrated ML probability, Isolation Forest anomaly score, graph risk score, and behavioral risk score; cost-model threshold optimization; outputs risk tier (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), uncertainty band, model version, and structured evidence. |
| **FR-07** | **SHAP Explainability & Reporting** | Global feature importance, local SHAP attributions, component risk breakdown, supporting transactions & 1–2 hop graph evidence, grounded narrative generator, downloadable JSON/Markdown/PDF investigation reports. |
| **FR-08** | **Transaction Replay Simulator** | Reproducible historical replay at configurable TPS/batch sizes, pause/resume/stop controls, duplicate prevention, live P50/P95/P99 latency and throughput telemetry, clearly labeled as historical simulation. |
| **FR-09** | **Investigation Dashboard (15 Pages)** | Executive Overview, Transaction Monitoring, Fraud Alerts, Transaction Details, Account Risk Profiles, Interactive Network Graph (Cytoscape.js), Fraud Investigation Workspace, Case Management, Model Comparison, Explainability Lab, Model Monitoring, Data Drift Monitoring, Benchmark Results, Audit Logs, User Settings. Full loading, empty, error, and disconnected states. |
| **FR-10** | **MLOps Control Plane** | MLflow tracking & Model Registry, DVC dataset versioning, Evidently drift detection, delayed-label performance monitoring, Prefect retraining pipelines, Champion–Challenger evaluation, automated quality gates, instant rollback, and deployment audit log. |
| **FR-11** | **Security & Governance** | JWT authentication (access + refresh), Argon2/bcrypt password hashing, RBAC (`admin`, `lead_investigator`, `analyst`, `ml_engineer`, `auditor`), strict input validation, API rate limiting, immutable audit logs, mandatory human review for consequential actions. |
| **FR-12** | **Comparative Benchmarking** | Reproducible CLI/API benchmark suite comparing Approaches A (LR baseline), B (tabular ML without graph), C (ML with graph features), and D (combined ML + anomaly + graph + behavioral) on identical chronological hold-out splits, plus independent Elliptic evaluation. |

---

## 5. Execution Profiles

| Dimension | Lightweight Profile (`dev` / `lite`) | Advanced Profile (`full` / `prod-like`) |
|---|---|---|
| **Relational DB** | SQLite (local file, WAL mode) | PostgreSQL 16 (Docker container) |
| **Graph Engine** | NetworkX (in-process) | NetworkX + optional Neo4j 5.x (behind `GraphStore` interface) |
| **Experiment Tracking** | Local MLflow file store (`./mlruns`) | MLflow Tracking Server + PostgreSQL backend + artifact store |
| **Workflow Orchestration** | Synchronous / CLI / FastAPI background tasks | Prefect Server + scheduled/triggered flows |
| **Drift Detection** | Evidently local JSON/HTML reports | Evidently scheduled jobs + persistent drift metrics |
| **Dataset Volume** | Configurable sample (e.g., 50k–250k PaySim rows) | Full PaySim (6.36M rows) & full Elliptic (203k nodes / 234k edges) |
| **Deployment** | `uvicorn` + `vite dev` locally | Docker Compose multi-service stack |

---

## 6. Non-Functional Requirements & Design Targets

- **Reproducibility:** Fixed global seeds (`random`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`), versioned feature schemas, DVC-tracked dataset hashes, and pinned dependencies.
- **Latency Targets (Design Goals to Benchmark):**
  - Single-transaction scoring API (pre-computed/incremental state): target P95 < 50 ms in Lightweight profile (actual measured P50/P95/P99 reported in benchmarks).
  - Real-time dashboard API responses: target P95 < 300 ms for paginated queries.
- **Data Integrity:** Zero future leakage enforced by automated chronological invariant tests.
- **UI Resilience:** Every frontend view implements explicit Loading (skeleton), Empty (no data yet), Error (with retry), and Disconnected (backend unreachable) states.
- **Portability:** Runs completely offline/locally without paid cloud APIs, GPUs, or Kubernetes.

---

## 7. High-Level Acceptance Criteria

1. Both Lightweight and Advanced profiles boot cleanly and pass automated integration tests.
2. Zero hardcoded statistics in frontend or benchmark reports; all charts and tables reflect live backend/artifact queries.
3. Chronological split and point-in-time feature calculations pass automated anti-leakage tests.
4. Benchmark suite executes end-to-end for Approaches A, B, C, and D on PaySim and graph evaluation on Elliptic, outputting real metrics (including any negative results where complexity does not improve performance).
5. Investigators can trace an alert from Transaction Monitoring -> Transaction Details -> SHAP Breakdown -> Network Graph -> Case Disposition -> Downloadable Report, with every step recorded in Audit Logs.
6. MLOps flow demonstrates: drift detection -> challenger training -> quality gate rejection/approval -> champion promotion -> rollback.
