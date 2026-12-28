# Implementation Plan: FraudGraph AI

**Document Status:** Draft (Planning Phase — Awaiting Approval)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Execution Protocol

Every module follows the mandatory **10-Step Completion Protocol**:
1. Define requirements and acceptance criteria.
2. Inspect existing implementation.
3. Present module-level implementation plan.
4. Implement **only** the approved module.
5. Execute relevant automated tests (`pytest` / `vitest` / `tsc`).
6. Perform manual functional verification.
7. Report **actual** observed test results and outputs.
8. Document limitations and unresolved issues.
9. Update `docs/PROGRESS.md`.
10. **Stop and wait for explicit user approval** before beginning the next module.

---

## 2. Module Breakdown & Dependencies

| Module | Name | Depends On | Primary Deliverables |
|---|---|---|---|
| **M1** | Core Infrastructure, Configuration, Database Schema & Migrations | None | `pyproject.toml`, `.env.example`, profile config (`lightweight` / `advanced`), SQLAlchemy 2.0 ORM models, Alembic migrations, repository base, structured logging, initial DB tests. |
| **M2** | Dataset Preparation, Validation, EDA & Chronological Splitting | M1 | PaySim ingestion (`lightweight` & `full` profiles), schema/quality validator, comprehensive EDA + 15 visualizations, initial NetworkX graph exploration, chronological `70/15/15` splitting, read-only `/api/v1/datasets/*` endpoints, and Dataset Intelligence dashboard page. |
| **M3** | Point-in-Time Feature Engineering Engine | M1, M2 | Causal `(step_ts, tx_seq)` feature pipeline (amount/type, rolling windows, recency, velocity, counterparty diversity, historical deviations), chronological splitter, anti-leakage unit test suite. |
| **M4** | Graph Intelligence Engine | M1, M2 | `GraphStore` protocol, `NetworkXGraphStore` (degree centrality, periodic PageRank, WCC, community detection, bounded cycle detection, 2-hop density, pass-through/fan-in/fan-out pattern detectors, temporal burstiness), optional `Neo4jGraphStore` adapter skeleton/tests. |
| **M5** | ML Training, Calibration, Combined Risk Scoring & Benchmarking | M3, M4 | LR, RF, XGBoost, LightGBM, Isolation Forest trainers; Optuna HPO; Validation probability calibration; `RiskScoringEngine` with cost-based threshold optimization & uncertainty; Benchmark runner (Approaches A, B, C, D + Elliptic). |
| **M6** | SHAP Explainability & Investigation Report Generator | M4, M5 | `TreeExplainer`/`LinearExplainer` integration, global & local SHAP payloads, what-if perturbation scorer, deterministic grounded narrative generator, downloadable JSON/Markdown/PDF investigation reports. |
| **M7** | FastAPI Backend, Auth/RBAC, Rate Limiting & Full API Surface | M1, M2, M5, M6 | JWT + Argon2/bcrypt auth, 5-role RBAC, sliding-window rate limiter, immutable `audit_logs`, all `/api/v1/*` REST routers, SSE `/replay/stream`, OpenAPI schema & API integration tests. |
| **M8** | MLOps Control Plane (MLflow, DVC, Evidently, Prefect) | M3, M4, M5, M7 | MLflow tracking & Model Registry integration, `dvc.yaml` stages, Evidently drift detector, Prefect `drift_monitor_flow` & `retraining_pipeline_flow`, Champion–Challenger quality gates & atomic rollback. |
| **M9** | Frontend Investigation Dashboard (15 Pages) | M7 | React + TypeScript + Tailwind CSS + Cytoscape.js + Recharts app; typed API client + auth refresh; all 15 required pages wired to real backend endpoints with Loading, Empty, Error, and Disconnected states. |
| **M10** | Docker Compose, GitHub Actions CI/CD & Final Verification | M7, M8, M9 | Multi-profile `docker-compose.yml` (PostgreSQL, optional Neo4j, MLflow, Prefect, Backend, Frontend), GitHub Actions CI workflow, end-to-end executed benchmark artifacts, final docs verification. |

---

## 3. Detailed Acceptance Criteria Per Module

### Module 1: Core Infrastructure, Config, DB & Migrations
- **Acceptance Criteria:**
  - `pyproject.toml` pins Python `>=3.11,<3.13` and reproducible dependencies.
  - `Settings` loads `.env` cleanly and switches between `PROFILE=lightweight` (SQLite) and `PROFILE=advanced` (PostgreSQL) without code edits.
  - Alembic initializes and migrates all 17 core tables on SQLite cleanly; ORM CRUD tests pass.

### Module 2: Dataset Ingestion, Sampling & Replay Simulator
- **Acceptance Criteria:**
  - PaySim and Elliptic loaders validate columns, reject malformed inputs, and never merge the two datasets.
  - Chronological sampler creates reproducible small samples preserving temporal order and fraud cases.
  - Submitting identical `idempotency_key` twice results in 1 DB row and `deduplicated=True`.
  - Replay simulator replays historical PaySim rows at configurable rate, reports real throughput and P50/P95/P99 latency, and marks every transaction `is_replay=True`.

### Module 3: Point-in-Time Feature Engineering Engine
- **Acceptance Criteria:**
  - Exact same feature code serves batch training and single-event replay scoring.
  - Automated anti-leakage test proves adding/mutating future transactions (`step > t`) never alters features at `step <= t`.
  - Chronological split enforces zero temporal overlap across Train / Val / Test.

### Module 4: Graph Intelligence Engine
- **Acceptance Criteria:**
  - `NetworkXGraphStore` computes all required algorithms (degree centrality, PageRank, WCC, communities, bounded cycles, 2-hop ego density, suspicious patterns, temporal metrics) strictly using edges prior to current transaction.
  - Bounded cycle detection respects depth/visit caps so pathological hubs do not hang.
  - Optional `Neo4jGraphStore` conforms to the same `GraphStore` interface.

### Module 5: ML Pipeline, Risk Scoring & Benchmarking
- **Acceptance Criteria:**
  - Trains LR, RF, XGBoost, LightGBM, and Isolation Forest with fixed seeds and training-only imbalance handling.
  - Calibration and cost-threshold selection occur strictly on Validation split (never Test).
  - Benchmark runner executes Approaches A, B, C, D on PaySim hold-out + Elliptic independent graph test, writing real JSON/Markdown reports and `benchmark_runs` DB rows without fabricated values.

### Module 6: SHAP Explainability & Investigation Reports
- **Acceptance Criteria:**
  - Returns exact additive SHAP values, top contributors, sub-score breakdown, 2-hop graph evidence, and grounded narrative.
  - Exports downloadable JSON, Markdown, and PDF reports containing the mandatory non-proof governance disclaimer.

### Module 7: FastAPI Backend & Security
- **Acceptance Criteria:**
  - All endpoints in `docs/API_CONTRACTS.md` implemented with Pydantic validation, JWT auth, RBAC enforcement (tested for 401/403), rate limiting (tested for 429), and immutable audit logging.
  - Case disposition requires `lead_investigator` or `admin` role (human review enforcement).

### Module 8: MLOps Control Plane
- **Acceptance Criteria:**
  - Training logs runs to MLflow and registers model versions.
  - Evidently detects injected synthetic distribution drift on test fixtures and persists a `drift_reports` record.
  - Drift **never** auto-promotes; promotion succeeds only when all Champion–Challenger gates pass; rollback restores prior Champion atomically and logs to `audit_logs`.

### Module 9: Frontend Investigation Dashboard
- **Acceptance Criteria:**
  - All 15 pages implemented in React + TypeScript + Tailwind + Cytoscape.js + Recharts.
  - Every page fetches real backend APIs (zero hardcoded KPI numbers or mock chart arrays).
  - Verified Loading, Empty, Error, and Disconnected UI states across views.

### Module 10: Packaging, CI/CD & Final Verification
- **Acceptance Criteria:**
  - `docker-compose.yml` brings up Advanced profile services cleanly.
  - GitHub Actions runs lint, typecheck, unit/integration/anti-leakage tests, and frontend build.
  - End-to-end smoke test & real executed benchmarks documented in `docs/PROGRESS.md`.
