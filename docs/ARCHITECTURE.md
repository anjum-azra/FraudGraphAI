# System Architecture: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Architectural Overview

FraudGraph AI follows a **modular, layered monolith + MLOps control plane** architecture. Core domain logic (feature engineering, graph intelligence, ML scoring, SHAP explainability) resides in pure Python libraries decoupled from web transport (`FastAPI`) and storage adapters (`SQLAlchemy` + `GraphStore`), allowing identical code to run in:
- **Lightweight Profile:** SQLite + NetworkX + local MLflow file store + synchronous/in-process runners.
- **Advanced Profile:** PostgreSQL + optional Neo4j + MLflow Tracking Server + Prefect + Evidently + Docker Compose.

```mermaid
flowchart TD
    subgraph Sources["Data Sources (Public / Synthetic Only)"]
        PaySim["PaySim Dataset (Primary Ledger)"]
        Elliptic["Elliptic Bitcoin (Graph Benchmark)"]
        Replay["Historical Replay Simulator"]
    end

    subgraph Ingestion["Ingestion & Validation Layer"]
        Validator["Pydantic Schema & Idempotency Validator"]
        IngestSvc["Transaction Ingestion Service"]
    end

    subgraph Intelligence["Core Risk & Graph Intelligence"]
        PIT["Point-in-Time Feature Engine"]
        GraphEngine["Graph Intelligence Engine (NetworkX / Neo4j Adapter)"]
        MLScoring["Supervised ML + Isolation Forest Scoring"]
        RiskEngine["Combined Cost-Aware Risk Scoring Engine"]
        SHAP["SHAP Explainability & Report Generator"]
    end

    subgraph Storage["Persistence Layer"]
        RDBMS["PostgreSQL / SQLite (SQLAlchemy 2.0 + Alembic)"]
        GraphDB["In-Memory / Persisted NetworkX or Neo4j"]
        ArtifactStore["Model & Benchmark Artifacts + DVC"]
    end

    subgraph MLOps["MLOps Control Plane"]
        MLflow["MLflow Tracking & Model Registry"]
        Evidently["Evidently Drift & Perf Monitor"]
        Prefect["Prefect Retraining & Gate Flows"]
    end

    subgraph Presentation["API & Investigation Dashboard"]
        API["FastAPI REST + SSE/WebSocket (JWT, RBAC, Rate Limit)"]
        UI["React + TypeScript + Tailwind + Cytoscape.js + Recharts"]
    end

    PaySim --> Replay
    PaySim --> IngestSvc
    Elliptic --> GraphEngine
    Replay --> Validator
    Validator --> IngestSvc
    IngestSvc --> RDBMS
    IngestSvc --> PIT
    IngestSvc --> GraphEngine

    PIT --> MLScoring
    GraphEngine --> PIT
    GraphEngine --> RiskEngine
    MLScoring --> RiskEngine
    RiskEngine --> SHAP
    RiskEngine --> RDBMS
    SHAP --> RDBMS

    RDBMS --> Evidently
    ArtifactStore --> MLScoring
    MLflow --> ArtifactStore
    Evidently --> Prefect
    Prefect --> MLflow

    RDBMS --> API
    GraphDB --> GraphEngine
    GraphEngine --> API
    SHAP --> API
    MLflow --> API
    API --> UI
```

---

## 2. Module Dependency Architecture

Dependencies strictly flow downward toward shared domain contracts (`core`). Domain engines must never import FastAPI routers or UI-specific concerns.

```mermaid
flowchart LR
    M1["M1: Core Config, DB & Migrations"]
    M2["M2: Ingestion, Sampling & Replay"]
    M3["M3: Point-in-Time Feature Engine"]
    M4["M4: Graph Intelligence Engine"]
    M5["M5: ML Pipeline & Combined Risk Engine"]
    M6["M6: SHAP Explainability & Reports"]
    M7["M7: FastAPI Backend & Security"]
    M8["M8: MLOps Control Plane"]
    M9["M9: React Investigation Dashboard"]
    M10["M10: Docker, CI/CD & Benchmarks"]

    M2 --> M1
    M3 --> M1
    M3 --> M2
    M4 --> M1
    M4 --> M2
    M5 --> M3
    M5 --> M4
    M6 --> M5
    M6 --> M4
    M7 --> M1
    M7 --> M2
    M7 --> M5
    M7 --> M6
    M8 --> M3
    M8 --> M4
    M8 --> M5
    M8 --> M7
    M9 --> M7
    M10 --> M7
    M10 --> M8
    M10 --> M9
```

---

## 3. Core Runtime Flows

### 3.1 Real-Time Replay & Scoring Sequence

```mermaid
sequenceDiagram
    participant Sim as Replay Simulator
    participant API as FastAPI / Ingestion
    participant DB as SQLite / PostgreSQL
    participant Graph as Graph Engine
    participant PIT as Point-in-Time Features
    participant Risk as Risk Scoring Engine
    participant Stream as SSE / Alert Queue

    Sim->>API: POST /api/v1/transactions/ingest (with Idempotency-Key)
    API->>DB: Check duplicate idempotency_key
    alt Duplicate Detected
        DB-->>API: Return existing assessment (idempotent)
    else New Transaction
        API->>DB: Persist raw transaction (is_replay=true)
        API->>PIT: Compute causal history features (strictly step <= t)
        API->>Graph: Query pre-tx node/edge metrics (strictly prior edges)
        PIT-->>Risk: Feature vector x_t
        Graph-->>Risk: Graph metrics g_t + pattern flags
        Risk->>Risk: Supervised ML + IsoForest + Graph + Behavioral -> Tier
        Risk->>DB: Persist risk_assessment & create Alert if tier >= MEDIUM
        API->>Graph: Incrementally update directed graph with edge t
        API-->>Stream: Emit scored event + latency telemetry
    end
```

### 3.2 Fraud Investigation & Explainability Flow

```mermaid
sequenceDiagram
    participant Analyst as Fraud Analyst
    participant UI as Investigation Dashboard
    participant API as FastAPI Backend
    participant SHAP as SHAP & Narrative Service
    participant Graph as Graph Intelligence Engine
    participant DB as Database + Audit Log

    Analyst->>UI: Open Alert / Transaction Details
    UI->>API: GET /api/v1/transactions/{id}
    UI->>API: GET /api/v1/transactions/{id}/explain
    API->>SHAP: Compute/fetch SHAP local contributions
    API->>Graph: Extract 2-hop ego subgraph & suspicious motifs
    SHAP-->>API: Attributions + grounded narrative
    Graph-->>API: Cytoscape-ready nodes & edges
    API-->>UI: Combined evidence payload
    Analyst->>UI: Record Case Disposition (Human Review)
    UI->>API: POST /api/v1/cases/{id}/disposition
    API->>DB: Save disposition + append immutable audit_log
```

### 3.3 MLOps Drift, Retraining & Champion–Challenger Gate

```mermaid
sequenceDiagram
    participant Sched as Prefect / CLI Trigger
    participant Evid as Evidently Monitor
    participant Train as Training Pipeline
    participant Gate as Quality Gate Evaluator
    participant Reg as MLflow Model Registry
    participant Audit as Deployment Audit Log

    Sched->>Evid: Compare recent window vs reference training window
    Evid-->>Sched: Drift Report (PSI / KS / feature drift flags)
    Note over Sched,Evid: Drift NEVER auto-promotes a model
    alt Drift exceeds threshold OR manual/scheduled trigger
        Sched->>Train: Train Challenger on updated chronological window
        Train->>Reg: Log Challenger params, metrics, calibration, seed
        Train->>Gate: Evaluate Challenger vs Champion on shared hold-out
        alt Challenger passes all quality gates
            Gate->>Reg: Promote Challenger -> Production (Champion -> Archived)
            Gate->>Audit: Record promotion decision & gate evidence
        else Challenger fails any gate
            Gate->>Reg: Keep current Champion active; tag Challenger Rejected
            Gate->>Audit: Record rejection reason & metric deltas
        end
    end
```

---

## 4. Directory Structure (Planned)

```text
FraudGraphAI/
├── AGENTS.md
├── pyproject.toml
├── .env.example
├── docker-compose.yml
├── dvc.yaml
├── docs/
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── DATA_MODEL.md
│   ├── API_CONTRACTS.md
│   ├── ML_PIPELINE.md
│   ├── EVALUATION_STRATEGY.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── THREAT_MODEL.md
│   └── PROGRESS.md
├── backend/
│   ├── alembic/                  # DB migrations
│   ├── app/
│   │   ├── main.py               # FastAPI entrypoint
│   │   ├── core/                 # Config, logging, security, RBAC, rate limit
│   │   ├── db/                   # SQLAlchemy models, session, repositories
│   │   ├── ingestion/            # PaySim/Elliptic loaders, validators, replay
│   │   ├── features/             # Point-in-time feature engine
│   │   ├── graph/                # GraphStore protocol, NetworkX, optional Neo4j
│   │   ├── ml/                   # Training, HPO, calibration, benchmarks
│   │   ├── scoring/              # Combined risk engine & cost thresholding
│   │   ├── explainability/       # SHAP, narrative builder, report exporter
│   │   ├── mlops/                # MLflow, Evidently, Prefect, promotion gates
│   │   └── api/                  # Versioned v1 routers & Pydantic schemas
│   └── tests/                    # Unit, integration, anti-leakage, API tests
├── frontend/
│   ├── package.json
│   ├── src/
│   │   ├── api/                  # Typed fetch client + auth/refresh + SSE
│   │   ├── components/           # Shared UI, Loading/Empty/Error/Disconnected
│   │   ├── pages/                # 15 investigation & MLOps pages
│   │   └── types/                # TypeScript API contracts
│   └── tests/
├── scripts/                      # Dataset download, sampling, benchmark CLI
├── artifacts/                    # Local models, SHAP backgrounds, reports (gitignored binaries)
└── .github/workflows/            # CI lint, typecheck, test, docker build
```

---

## 5. Key Architectural Decisions (ADRs)

1. **ADR-01: Dual-Profile Storage via SQLAlchemy 2.0 + Alembic**  
   All relational persistence avoids vendor-locked SQL where possible, using portable types (e.g., JSON/Text abstractions) so tests and lightweight dev run cleanly on SQLite while Advanced mode runs on PostgreSQL 16.
2. **ADR-02: `GraphStore` Abstraction (NetworkX Primary, Neo4j Optional)**  
   A clean Python `Protocol` (`GraphStore`) exposes `add_transaction_edge`, `get_node_metrics`, `get_ego_subgraph`, `detect_bounded_cycles`, and `find_suspicious_patterns`. Module 4 implements and verifies `NetworkXGraphStore` thoroughly; `Neo4jGraphStore` is an optional adapter enabled via `GRAPH_BACKEND=neo4j` in the Advanced profile without duplicating business logic.
3. **ADR-03: Strict Separation of PaySim and Elliptic Datasets**  
   PaySim represents account-level ledger transfers (`orig -> dest`) with explicit amounts/balances; Elliptic represents Bitcoin UTXO transaction-to-transaction flows with anonymized features. Merging them would violate semantic and statistical integrity. Both datasets are supported independently through dataset-specific adapters and evaluated separately.
4. **ADR-04: Point-in-Time Causal State Machine**  
   Both training feature extraction and live replay scoring execute the **exact same feature/graph computation code** over chronologically ordered events `(step_ts, tx_seq)` so training-serving skew and future data leakage are structurally eliminated.
5. **ADR-05: Deterministic Grounded Narratives (No Hallucinated LLM Explanations)**  
   Human-readable transaction narratives are synthesized deterministically from verified SHAP feature contributions, normalized risk sub-scores, and observed graph motifs—ensuring zero hallucination and 100% auditability without external LLM API keys.
