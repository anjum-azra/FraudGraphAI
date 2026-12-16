# FraudGraph AI

**Explainable Graph-Based Financial Fraud Detection and Risk Intelligence Platform**

> **Current Implementation Status:** Module 1 (Project Foundation and Core Infrastructure) implemented. Modules 2–10 (Dataset Ingestion, Feature Engineering, Graph Engine, ML Models, SHAP Explainability, MLOps, and Full Investigation Pages) are scheduled in sequential modules per [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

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
python scripts/create_admin.py --username admin --email admin@fraudgraph.local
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
python scripts/create_admin.py --username admin --email admin@fraudgraph.local
PYTHONPATH=backend uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

```bash
cd frontend && cp .env.example .env && npm ci && npm run dev
```

---

## Automated Testing & Quality Checks

### Backend (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m ruff check backend/app backend/tests scripts
.\.venv\Scripts\python.exe -m mypy backend/app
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
docker compose exec backend python scripts/create_admin.py --username admin --email admin@fraudgraph.local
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
