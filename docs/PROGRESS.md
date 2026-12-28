# Project Progress Tracker: FraudGraph AI

**Current Phase:** Module 1 Verified — Module 2 Pre-Implementation Review (Blocked on PaySim Dataset Availability + Clarification Items)  
**Last Updated:** 2026-12-28

---

## 1. Module Status Matrix

| Module | Scope | Status | Tests Passed | Notes / Blockers |
|---|---|---|---|---|
| **M0** | Architecture & Planning Docs (10 files) | `Completed (Approved)` | N/A (Docs) | Approved prior to Module 1. |
| **M1** | Core Config, DB Schema & Alembic Migrations | `Completed (Verified Locally)` | Backend: `13/13` pytest, `ruff`, `mypy`; Frontend: `5/5` vitest, `eslint`, `tsc`, `prettier`, `vite build` | PostgreSQL & Docker not verified locally (neither installed on host). |
| **M2** | Dataset Preparation & Exploratory Data Analysis | `Blocked (Pre-Implementation)` | — | Actual PaySim CSV not found locally and Kaggle credentials absent; minor doc-vs-M2-prompt clarifications identified. |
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
| 2026-12-28 | Use `HttpOnly` refresh cookie + double-submit `fg_csrf_token` header for browser auth, plus optional JSON `refresh_token` body for non-browser API clients. | Satisfies both Module 1 browser CSRF security and `docs/API_CONTRACTS.md` API flexibility without storing refresh tokens in `localStorage`. |
| 2026-12-28 | Add `UTCDateTime` SQLAlchemy `TypeDecorator` in `backend/app/db/base.py`. | Prevents naive/aware `datetime` comparison errors across SQLite and PostgreSQL. |

---

## 3. Module 1 Completion Log

- **Status:** Implemented & verified locally (SQLite lightweight profile).
- **Automated Test & Check Results (Observed 2026-12-28):**
  - `.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests scripts` -> `All checks passed!`
  - `.\.venv\Scripts\python.exe -m mypy backend/app` -> `Success: no issues found in 36 source files`
  - `.\.venv\Scripts\python.exe -m pytest -v` -> `13 passed, 2 warnings in 16.17s`
  - `.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini -x db_url=sqlite:///./data/fraudgraph_dev.db upgrade head` -> `Running upgrade  -> 0001_initial_auth_and_audit` (`0001_initial_auth_and_audit (head)`)
  - Frontend (`frontend/`):
    - `npm run format:check` -> `All matched files use Prettier code style!`
    - `npm run lint` -> `0 errors, 2 warnings` (`react-refresh/only-export-components`)
    - `npm run typecheck` (`tsc --noEmit`) -> exit `0`
    - `npm test` (`vitest run`) -> `Test Files 1 passed (1), Tests 5 passed (5)`
    - `npm run build` (`tsc -b && vite build`) -> `dist/assets/index-jFza3lbB.js 256.22 kB`, exit `0`
- **Known Limitations & Unverified Items:**
  - PostgreSQL (`psycopg`) live database connection and `docker compose up --build` are **NOT VERIFIED** because Docker and PostgreSQL are not installed on the local Windows machine.
  - Remote GitHub Actions CI run is **NOT VERIFIED** (repo has not been pushed).
  - Live interactive browser verification against running `uvicorn` + `vite` processes was not run interactively; HTTP/cookie/RBAC flows were verified via `FastAPI TestClient` and frontend flows via `Vitest` + `Testing Library` (`fetch` mocked in unit tests).
- **Approval Status:** Awaiting user review & resolution of Module 2 dataset blocker before starting Module 2 implementation.
