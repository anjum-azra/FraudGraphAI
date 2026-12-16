# Threat Model & Security Architecture: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Scope & Trust Boundaries

FraudGraph AI handles **public and synthetic datasets only** (PaySim, Elliptic Bitcoin) and simulated replay events. It does not connect to production payment rails or store real customer PII. Nonetheless, it enforces production-grade application, API, data, and ML lifecycle security controls.

```mermaid
flowchart LR
    User["Authenticated User / Browser"] -->|"TLS / HTTPS + JWT Bearer"| API["FastAPI Boundary (Auth, RBAC, Rate Limit, Pydantic)"]
    Replay["Replay CLI / Simulator"] -->|"JWT Service Token + Idempotency-Key"| API
    API -->|"Parameterized ORM Queries"| DB["SQLite / PostgreSQL"]
    API -->|"Read/Write Scoped Artifacts"| Store["Model & Report Artifacts"]
    API -->|"Internal Calls"| ML["ML & SHAP Engine"]
    MLOps["Prefect / MLflow"] -->|"Gate Checks + Audit Log"| DB
```

**Trust Boundaries:**
1. **TB-1 (Client -> API):** Untrusted HTTP inputs, credentials, query filters, transaction payloads, what-if perturbations.
2. **TB-2 (Dataset / Replay -> Ingestion):** External CSV files or replay payloads; risk of malformed schema, path traversal, or memory exhaustion.
3. **TB-3 (MLOps -> Production Champion):** Model artifacts and retraining triggers; risk of silent performance degradation, unsafe auto-promotion, or pickled artifact tampering.

---

## 2. STRIDE Threat Analysis & Mitigations

| Category | Threat Scenario | Mitigation Controls |
|---|---|---|
| **Spoofing** | Forged JWTs, weak passwords, credential brute-forcing on `/auth/login`. | Short-lived JWT access tokens (`15–30 min`) + rotating refresh tokens; Argon2id/bcrypt password hashing; per-IP & per-account login rate limiting; strong `JWT_SECRET_KEY` required via env (never hardcoded in production). |
| **Tampering** | Modifying transaction amounts, replay flags, audit logs, or serialized model artifacts. | Transactions and `audit_logs` are append-only in application logic (no DELETE/PUT endpoints); SQLAlchemy parameterized queries prevent SQLi; SHA-256 checksums stored in `model_versions` & DVC manifests and verified before loading artifacts. |
| **Repudiation** | Analyst or ML engineer denies approving a high-risk case disposition or promoting/rolling back a faulty model. | Every auth event, case creation/note/disposition, risk weight edit, model promotion, and rollback writes an immutable `audit_logs` record (`actor_user_id`, `role`, `action`, `resource`, `details_json`, `ip_address`, `created_at`). |
| **Information Disclosure** | Leakage of stack traces, secrets, internal DB paths, or unauthorized access to audit trails / user lists. | Structured error handler hides raw tracebacks in non-debug mode; `.env` excluded from git; strict RBAC (`auditor`/`admin` required for `/audit-logs` and `/users`); password hashes never serialized in Pydantic response schemas. |
| **Denial of Service** | Graph explosion on super-hub nodes (2-hop or cycle DFS hang), oversized batch uploads, or API flooding. | Bounded cycle DFS (`max_depth=4`, `max_visited_nodes=500`); subgraph endpoint node/edge caps (`max_nodes=250`); batch ingestion cap (`<= 1,000` tx/request); FastAPI sliding-window rate limiter returning `429`. |
| **Elevation of Privilege** | Read-only `analyst` or `auditor` invoking `lead_investigator` dispositions, `ml_engineer` model promotions, or `admin` user creation. | Server-side dependency injection `require_roles(...)` on every protected router; default-deny RBAC policy tested in automated security suite. |

---

## 3. Domain-Specific Financial Crime & ML Risks

1. **Automated Accusation / Over-Reliance Risk:**  
   - *Risk:* Treating a high risk score (`CRITICAL`) as legal proof of fraud.  
   - *Control:* Every API payload, UI badge, and downloadable report includes an explicit non-proof governance disclaimer; cases cannot be closed as `confirmed_suspicious` without an explicit human `lead_investigator` / `admin` disposition and written rationale.
2. **Dataset Provenance Confusion:**  
   - *Risk:* Mistaking PaySim historical replay or synthetic stress transactions for real banking events, or merging incompatible PaySim and Elliptic schemas.  
   - *Control:* `dataset_source`, `is_replay`, and `is_synthetic` boolean/enum fields persisted on every transaction and visibly badged in the UI; loaders reject mismatched schemas.
3. **Unsafe Drift-Triggered Auto-Promotion:**  
   - *Risk:* Data drift causes automatic retraining and blind deployment of a worse or uncalibrated model.  
   - *Control:* Drift detection can trigger a Challenger training run, but promotion to Champion is strictly blocked unless all 6 validation quality gates pass (PR-AUC, FPR, Cost Loss, Calibration, Latency, Anti-Leakage).
4. **Future Data Leakage Leading to Inflated Confidence:**  
   - *Risk:* Future transactions or ground-truth labels leak into graph features or scalers, causing catastrophic live drop-off.  
   - *Control:* Causal point-in-time architecture + mandatory automated anti-leakage tests in CI.

---

## 4. Secret Management & Secure Coding Rules

- `.env` is gitignored; `.env.example` contains only safe non-secret placeholders (`CHANGE_ME_DEV_ONLY`).
- No `eval()`, `exec()`, or untrusted `pickle.loads()` on user-supplied uploads; model loading reads only server-registered artifact paths verified against `model_versions` checksums (preferring `joblib`/native XGBoost/LightGBM JSON/UBJ formats where applicable).
- CORS origins explicitly configured via `CORS_ORIGINS` environment variable (no wildcard `*` with credentials).
