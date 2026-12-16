# Project Progress Tracker: FraudGraph AI

**Current Phase:** Phase 0 — Architecture & Planning (Complete — Awaiting User Approval)  
**Last Updated:** 2026-12-16

---

## 1. Module Status Matrix

| Module | Scope | Status | Tests Passed | Notes / Blockers |
|---|---|---|---|---|
| **M0** | Architecture & Planning Docs (10 files) | `Completed (Pending Approval)` | N/A (Docs) | Created all 10 planning documents; waiting for user approval before M1. |
| **M1** | Core Config, DB Schema & Alembic Migrations | `Not Started` | — | — |
| **M2** | Dataset Ingestion, Sampling & Replay Simulator | `Not Started` | — | — |
| **M3** | Point-in-Time Feature Engineering Engine | `Not Started` | — | — |
| **M4** | Graph Intelligence Engine (NetworkX / Neo4j) | `Not Started` | — | — |
| **M5** | ML Training, Calibration, Risk Scoring & Benchmarks | `Not Started` | — | — |
| **M6** | SHAP Explainability & Report Generator | `Not Started` | — | — |
| **M7** | FastAPI Backend, Auth/RBAC, Rate Limit & APIs | `Not Started` | — | — |
| **M8** | MLOps Control Plane (MLflow, DVC, Evidently, Prefect) | `Not Started` | — | — |
| **M9** | React + TS Investigation Dashboard (15 Pages) | `Not Started` | — | — |
| **M10** | Docker Compose, CI/CD & Final Verification | `Not Started` | — | — |

---

## 2. Decision Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-16 | Keep PaySim and Elliptic strictly separated via dataset-specific adapters. | Incompatible entity semantics (account ledger vs. UTXO transaction DAG) and anonymized vs. monetary features. |
| 2026-12-16 | Implement `NetworkXGraphStore` behind a `GraphStore` protocol with optional `Neo4jGraphStore`. | Satisfies Lightweight local execution without Docker/Neo4j while preserving clean upgrade path for Advanced profile. |
| 2026-12-16 | Use deterministic grounded narrative templates for SHAP explanations. | Ensures zero hallucination, 100% auditability, and no external paid LLM API dependency. |
| 2026-12-16 | Target Python `>=3.11,<3.13` in `pyproject.toml` (local Python 3.12.1 detected; Docker uses `python:3.11-slim`). | Ensures compatibility across local dev environment and specified Python 3.11 target runtime. |

---

## 3. Module Completion Log Template (Used Starting M1)

For every completed module, append:
- **Files Created / Modified**
- **Automated Test Results** (exact command + observed pass/fail/skip counts)
- **Manual Verification Performed**
- **Known Limitations & Unresolved Issues**
- **Approval Status**
