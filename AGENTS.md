# AGENTS.md — Engineering Rules & Operating Guide for FraudGraph AI

This repository implements **FraudGraph AI**, an Explainable Graph-Based Financial Fraud Detection and Risk Intelligence Platform. All contributors and AI coding agents MUST follow the rules below without exception.

---

## 1. Non-Negotiable Engineering Rules

1. **No Fabricated Results:** Never invent, hardcode, or estimate model metrics, PR-AUC/ROC-AUC scores, latency figures, drift reports, or dashboard statistics. Every number must come from executed pipelines, databases, or verified artifact files.
2. **Anti-Leakage & Chronological Integrity:**
   - Use chronological Train / Validation / Hold-Out Test splits (`step` on PaySim, `time_step` on Elliptic).
   - Compute all behavioral and graph features strictly point-in-time using only information available at or prior to the current transaction `(step_ts, tx_seq)`.
   - Fit scalers, encoders, class-imbalance handling, calibration, and thresholds strictly on Train/Validation splits—never on Test data.
3. **Dataset Discipline:**
   - Primary transaction dataset: **PaySim**. Independent graph evaluation dataset: **Elliptic Bitcoin**.
   - **Never merge** PaySim and Elliptic.
   - **Never invent** unavailable attributes (device IDs, customer demographics, geo-IPs) unless explicitly marked `is_synthetic=True` in stress-test tools.
   - Clearly tag historical replay (`is_replay=True`) vs. synthetic events (`is_synthetic=True`).
4. **Honest Evaluation & Model Selection:**
   - Never select models by accuracy alone; evaluate with PR-AUC, ROC-AUC, Precision, Recall, F1, FPR, Confusion Matrix, Cost Loss, Brier Score, and P50/P95/P99 latency.
   - Compare models **with and without graph features** (Approaches A, B, C, D) on identical hold-out test splits, and report actual results honestly—including cases where complex models underperform simpler ones.
5. **Governance & Human Review:**
   - Fraud scores are **risk indicators, not proof of criminal activity**.
   - Consequential case dispositions require human review (`lead_investigator` / `admin` role).
   - Data drift detection **must never** automatically promote a model without passing all Champion–Challenger validation gates.
6. **Dual-Profile Local Execution:**
   - **Lightweight Profile:** SQLite + NetworkX + local filesystem MLflow/artifacts + small chronological sample. Must run locally with zero paid APIs, GPUs, or Kubernetes.
   - **Advanced Profile:** PostgreSQL + optional Neo4j + MLflow Server + Evidently + Prefect + Docker Compose.
7. **Real Backend Integration:** Every frontend chart, KPI, table, and report must consume real backend APIs and implement Loading, Empty, Error, and Disconnected states.

---

## 2. Mandatory Module Workflow (10-Step Protocol)

Do **not** skip ahead across modules. For every module (`M1` through `M10`):
1. Define requirements and acceptance criteria.
2. Inspect existing codebase before editing.
3. Present a concise implementation plan.
4. Implement **only** the approved module.
5. Execute automated tests (`pytest`, `ruff`, `mypy`, and frontend `tsc`/`vitest` when applicable).
6. Perform manual functional verification.
7. Report **actual observed** test outputs (never extrapolate or omit failures).
8. Document limitations and unresolved issues.
9. Update `docs/PROGRESS.md`.
10. **Stop and wait for explicit user approval** before starting the next module.

---

## 3. Planned Code & Quality Standards

- **Backend:** Python 3.11+ (`>=3.11,<3.13`), FastAPI, SQLAlchemy 2.0, Pydantic v2, Alembic, NetworkX, Scikit-learn, XGBoost, LightGBM, SHAP, MLflow, Evidently, Prefect, Pytest.
  - Typed interfaces across domain modules (`mypy` clean).
  - Clean separation: domain modules (`ingestion`, `features`, `graph`, `ml`, `scoring`, `explainability`, `mlops`) must not depend on FastAPI HTTP transport.
  - Preserve existing docstrings/comments unrelated to changes; write concise docstrings on all new public classes/functions.
- **Frontend:** React 18+, TypeScript (strict mode), Tailwind CSS, Cytoscape.js, Recharts, Vite.
- **Security:** JWT + Argon2/bcrypt + RBAC + rate limiting + Pydantic input validation + append-only `audit_logs`. Never commit `.env` secrets or raw dataset binaries.

---

## 4. Reference Documentation

- [PRD.md](docs/PRD.md) — Product requirements, personas, profiles, non-functional targets.
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — System diagrams, module dependencies, ADRs.
- [DATA_MODEL.md](docs/DATA_MODEL.md) — PaySim/Elliptic specs and relational/graph schemas.
- [API_CONTRACTS.md](docs/API_CONTRACTS.md) — REST/SSE contracts, RBAC, and 15-page mapping.
- [ML_PIPELINE.md](docs/ML_PIPELINE.md) — Feature engineering, graph algorithms, risk scoring, SHAP, MLOps.
- [EVALUATION_STRATEGY.md](docs/EVALUATION_STRATEGY.md) — Benchmarking Approaches A–D, metrics, anti-leakage audits.
- [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Module M1–M10 roadmap and acceptance criteria.
- [THREAT_MODEL.md](docs/THREAT_MODEL.md) — STRIDE analysis, domain ML threats, security controls.
- [PROGRESS.md](docs/PROGRESS.md) — Live module status, decision log, test results.
