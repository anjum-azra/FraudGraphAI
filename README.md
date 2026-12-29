# FraudGraph AI

**Explainable Graph-Based Financial Fraud Detection and Risk Intelligence Platform**

> **Current Implementation Status:** Modules 1–6 implemented and verified on real PaySim (`lightweight` profile: `261,111` rows, `143` causal features in Set E, `381,249` graph nodes, `25` pattern candidates, `20` ring candidates, `7/7` synthetic suite checks, `selected_model_v1` & `selected_anomaly_v1` frozen). Modules 7–10 remain scheduled per [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

> **Governance Disclaimer:** FraudGraph AI processes only public/synthetic datasets and produces **risk indicators for investigative triage—never proof of criminal activity**. Consequential decisions require human investigator review.

---

## Technology Stack

- **Backend:** Python 3.11+ (`>=3.11,<3.13`), FastAPI, Uvicorn, Pydantic v2 & Pydantic Settings, SQLAlchemy 2.0, Alembic, Argon2id (`argon2-cffi`), PyJWT, Pytest, HTTPX, Ruff, MyPy
- **Database Profiles:** SQLite (Lightweight local default) | PostgreSQL 16 (Advanced profile)
- **Frontend:** React 18, TypeScript (strict), Vite, Tailwind CSS, React Router, TanStack Query, Vitest, React Testing Library
- **Infrastructure:** Docker, Docker Compose, GitHub Actions CI

---

## Prerequisites

- **Python:** 3.11 or 3.12
- **Node.js:** 20+ and **npm** 10+
- **Git:** 2.x+
- *(Optional)* Docker Desktop / Docker Engine for the Advanced PostgreSQL profile

---

## Quick Start — Lightweight Local Development (Windows PowerShell)

No Docker, Neo4j, Redis, MLflow, or GPU is required for Module 1 lightweight development.

### 1. Configure Environment

```powershell
Copy-Item .env.example .env
# Optional: generate a fresh local JWT secret
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 2. Backend Setup, Database Migration & Initial Admin

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Apply Alembic migrations (creates SQLite DB at ./data/fraudgraph_dev.db)
alembic -c backend/alembic.ini upgrade head

# Create the initial administrator securely (prompts for password)
python scripts/create_admin.py --username admin --email admin@example.com
```

Start the FastAPI backend:

```powershell
$env:PYTHONPATH = "backend"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Swagger UI / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Health / Readiness:** `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/ready`

### 3. Frontend Setup & Startup

In a second PowerShell terminal:

```powershell
Set-Location frontend
Copy-Item .env.example .env
npm ci
npm run dev
```

Open `http://localhost:5173` and sign in using the administrator account you created.

---

## Bash / Linux / macOS Equivalent Commands

```bash
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
alembic -c backend/alembic.ini upgrade head
python scripts/create_admin.py --username admin --email admin@example.com
PYTHONPATH=backend uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

```bash
cd frontend && cp .env.example .env && npm ci && npm run dev
```

---

## Module 2 — PaySim Dataset Preparation & EDA (Windows PowerShell)

1. Download **PaySim** from Kaggle (`https://www.kaggle.com/datasets/ealaxi/paysim1`) or configure `%USERPROFILE%\.kaggle\kaggle.json` and run:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

Expected file location: `data/raw/PS_20174392719_1491204439457_log.csv`

2. Execute the complete reproducible Module 2 pipeline (ingestion, validation, preprocessing, 70/15/15 chronological splitting, EDA, graph exploration, and 15 visualizations):

```powershell
# Lightweight profile (contiguous earliest time-step groups, suitable for low-resource laptops)
.\.venv\Scripts\python.exe scripts/run_module2_pipeline.py --profile lightweight

# Or Full dataset profile (chunked Parquet streaming)
.\.venv\Scripts\python.exe scripts/run_module2_pipeline.py --profile full
```

Individual step scripts are also available:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --profile lightweight
.\.venv\Scripts\python.exe scripts/run_eda.py --profile lightweight
```

---

## Module 3 — Feature Engineering & Validation (Windows PowerShell)

```powershell
# Generate 113 point-in-time features, fitted sklearn preprocessing, registry, quality report & benchmarks
.\.venv\Scripts\python.exe scripts/generate_features.py --profile lightweight

# Verify schema consistency, excluded leakage columns, and zero NaN/Inf
.\.venv\Scripts\python.exe scripts/validate_features.py

# Benchmark single-transaction sequential replay latency
.\.venv\Scripts\python.exe scripts/benchmark_features.py --sample-rows 5000
```

### Module 4 — Supervised ML Training & Evaluation (PowerShell)

```powershell
# Train Dummy, Logistic Regression, Random Forest, XGBoost, LightGBM + ablations/calibration/threshold
.\.venv\Scripts\python.exe scripts/train_models.py

# Re-verify held-out test metrics from frozen artifact (artifacts/models/selected_model_v1)
.\.venv\Scripts\python.exe scripts/evaluate_models.py

# Score one validation feature row or one raw sample transaction
.\.venv\Scripts\python.exe scripts/predict_transaction.py --row-index 0
.\.venv\Scripts\python.exe scripts/predict_transaction.py --raw-sample
```

### Module 5 — Unsupervised Anomaly Detection (PowerShell)

```powershell
# Train Isolation Forest, LOF (novelty=True), Statistical Baseline + compare with M4
.\.venv\Scripts\python.exe scripts/train_anomaly.py

# Re-verify frozen artifact (artifacts/anomaly/selected_anomaly_v1)
.\.venv\Scripts\python.exe scripts/evaluate_anomaly.py

# Score one validation feature row or one raw sample transaction with behavioral indicators
.\.venv\Scripts\python.exe scripts/score_anomaly.py --row-index 0
.\.venv\Scripts\python.exe scripts/score_anomaly.py --raw-sample
```

### Module 6 — Temporal Graph Intelligence & Fraud Rings (PowerShell)

```powershell
# Build temporal MultiDiGraph, Feature Set E (143 cols), pattern/ring scan, synthetic suite & Exp A..D
.\.venv\Scripts\python.exe scripts/build_graph_intelligence.py

# Investigate a bounded 1..3-hop account neighborhood from cached graph index
.\.venv\Scripts\python.exe scripts/investigate_account.py --hops 2
```

---

## Automated Testing & Quality Checks

### Backend & Data Pipeline (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests ml graph scripts tests
.\.venv\Scripts\python.exe -m mypy backend/app ml graph
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend (PowerShell)

```powershell
Set-Location frontend
npm run lint
npm run format:check
npm run typecheck
npm test
npm run build
Set-Location ..
```

---

## Docker Compose (Advanced PostgreSQL Profile)

```powershell
Copy-Item .env.example .env
# Edit .env: set a strong JWT_SECRET_KEY before starting containers
docker compose up --build
```

Services started:
- `postgres` (PostgreSQL 16 on `5432`)
- `backend` (FastAPI + Alembic auto-migration on `8000`)
- `frontend` (Nginx serving production Vite build on `3000`)

Create the initial administrator inside the running backend container:

```powershell
docker compose exec backend python scripts/create_admin.py --username admin --email admin@example.com
```

---

## Troubleshooting

- **`JWT_SECRET_KEY` error on startup in staging/production:** Replace the `CHANGE_ME_DEV_ONLY...` placeholder in `.env` with a 32+ character cryptographic secret and set `COOKIE_SECURE=true`.
- **SQLite file not found:** Run `alembic -c backend/alembic.ini upgrade head` from the repository root before starting `uvicorn` or `create_admin.py`.
- **Browser refresh fails with 401/403 locally:** Ensure the frontend accesses the backend via a matching host (`localhost` vs `127.0.0.1`) listed in `CORS_ORIGINS` so cookies and `X-CSRF-Token` align cleanly.

---

## Current Limitations (Module 1)

- Fraud detection models, PaySim/Elliptic ingestion, graph analytics, transaction replay, SHAP explanations, and MLOps pipelines are **not yet implemented** (reserved for Modules 2–8).
- Only Overview, Audit Logs, and Settings/User Management pages are active in the dashboard; future pages are visibly disabled.
- PostgreSQL and Docker Compose configurations are authored and documented, but live container execution requires Docker/PostgreSQL installed on the host.

