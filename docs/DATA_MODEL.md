# Data Model & Dataset Strategy: FraudGraph AI

**Document Status:** Draft (Planning Phase)  
**Version:** 1.0.0  
**Last Updated:** 2026-12-16

---

## 1. Dataset Strategy

FraudGraph AI uses **two strictly separated public datasets**. They are never merged, concatenated, or cross-joined.

### 1.1 Primary Transaction Dataset: PaySim

- **Source & Citation:** PaySim synthetic mobile money simulator (Lopez-Rojas et al., 2016), publicly distributed via Kaggle (`ealaxi/paysim1`).
- **License:** CC BY-SA 4.0 (synthetic data generated using simulator calibrated on aggregate mobile money logs).
- **Scale (Full):** 6,362,620 transactions across 743 hourly `step` intervals (~30 days).
- **Schema:**

| Column | Type | Description | Notes / Limitations |
|---|---|---|---|
| `step` | `int` | Simulation hour (`1..743`) | Hourly resolution only; multiple transactions share the same `step`, requiring stable `tx_seq` tie-breaking. |
| `type` | `str` | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | Fraud in PaySim occurs exclusively in `TRANSFER` and `CASH_OUT` types. |
| `amount` | `float` | Transaction amount in local currency units | Skewed heavy-tailed distribution. |
| `nameOrig` | `str` | Originator account ID (`C...` or `M...`) | Prefix `C` = Customer, `M` = Merchant. |
| `oldbalanceOrg` | `float` | Originator balance before transaction | **Known limitation:** Sometimes `0` or inconsistent with `amount` due to simulator rules/fraud drains. |
| `newbalanceOrig` | `float` | Originator balance after transaction | Known leakage risk if naive balance-zeroing artifacts are misinterpreted; documented and analyzed explicitly. |
| `nameDest` | `str` | Recipient account ID (`C...` or `M...`) | `M` merchant accounts often lack destination balance tracking (`0`). |
| `oldbalanceDest` | `float` | Recipient balance before transaction | Often `0` for `M` accounts or unrecorded accounts. |
| `newbalanceDest` | `float` | Recipient balance after transaction | Same limitation as `oldbalanceDest`. |
| `isFraud` | `int` (`0/1`) | Ground-truth fraud indicator (~0.129% positive rate, 8,213 positives) | Severe class imbalance (~1:774). |
| `isFlaggedFraud` | `int` (`0/1`) | Legacy rule flag (`TRANSFER` > 200,000, 16 positives) | **Excluded from ML features** when benchmarking pure detection, or explicitly analyzed as legacy baseline. |

- **Missing Values:** PaySim CSV has no `NaN` nulls in standard releases, though `0.0` balances on `M*` accounts represent unrecorded merchant balances rather than true zero balance.
- **Attribute Integrity Policy:** PaySim contains **no device IDs, IP addresses, geo-locations, or customer demographics**. FraudGraph AI **will not invent** these attributes. Any optional synthetic replay metadata is explicitly marked `is_synthetic=true` and excluded from PaySim benchmark training.
- **Lightweight Sampling Strategy:** For low-resource development, a **chronological contiguous window** or **chronological account-preserving sample** (e.g., first $N$ steps or sampled subgraph of active accounts preserving exact chronological ordering and realistic fraud prevalence) is generated with a fixed seed and tracked via metadata/DVC. Random row-dropping without account/time awareness is avoided because it breaks velocity and graph connectivity.

### 1.2 Independent Graph Evaluation Dataset: Elliptic Bitcoin

- **Source & Citation:** Elliptic Data Set (Weber et al., 2019), publicly available on Kaggle (`ellipticco/elliptic-data-set`).
- **License:** Elliptic research license / Kaggle terms (anonymized public blockchain graph).
- **Scale:** 203,769 Bitcoin transaction nodes, 234,355 directed payment-flow edges, across 49 discrete time steps (~2-week intervals).
- **Files & Schema:**
  - `elliptic_txs_classes.csv`: `txId` (`int`), `class` (`"1"` = illicit [4,545 / ~2.2%], `"2"` = licit [42,019 / ~20.6%], `"unknown"` [157,205 / ~77.2%]).
  - `elliptic_txs_edgelist.csv`: `txId1`, `txId2` (directed UTXO payment flow edge).
  - `elliptic_txs_features.csv`: `txId`, `time_step` (`1..49`), `feat_1..feat_93` (local transaction features), `feat_94..feat_165` (1-hop aggregated neighbor features).
- **Limitations:**
  - Features are anonymized (`feat_1..feat_165`)—SHAP on Elliptic maps to anonymized feature indices and graph topology rather than domain monetary fields.
  - ~77% of nodes are unlabeled (`unknown`); unlabeled nodes participate in graph structure/topology computation but are excluded from supervised classification loss.
  - Represents a transaction-to-transaction UTXO DAG rather than an account-to-account ledger—hence **never merged with PaySim**.

---

## 2. Relational Database Schema

Designed for SQLAlchemy 2.0 + Alembic compatibility across **SQLite** (Lightweight) and **PostgreSQL 16** (Advanced).

```mermaid
erDiagram
    DATASETS ||--o{ TRANSACTIONS : "contains"
    DATASETS ||--o{ ACCOUNTS : "contains"
    ACCOUNTS ||--o{ TRANSACTIONS : "originates (orig_account_id)"
    ACCOUNTS ||--o{ TRANSACTIONS : "receives (dest_account_id)"
    TRANSACTIONS ||--o| TRANSACTION_FEATURES : "has point-in-time"
    TRANSACTIONS ||--o{ RISK_ASSESSMENTS : "scored by"
    MODEL_VERSIONS ||--o{ RISK_ASSESSMENTS : "produces"
    RISK_ASSESSMENTS ||--o| EXPLANATIONS : "explained by"
    RISK_ASSESSMENTS ||--o{ ALERTS : "triggers"
    CASES ||--o{ CASE_ALERTS : "groups"
    ALERTS ||--o{ CASE_ALERTS : "linked to"
    CASES ||--o{ CASE_NOTES : "documented by"
    USERS ||--o{ CASES : "assigned to"
    USERS ||--o{ AUDIT_LOGS : "performs"
    MODEL_VERSIONS ||--o{ BENCHMARK_RUNS : "evaluated in"
    MODEL_VERSIONS ||--o{ DRIFT_REPORTS : "monitored by"
    REPLAY_SESSIONS ||--o{ TRANSACTIONS : "emits"
```

### 2.1 Core Tables Specification

| Table | Key Columns | Purpose & Constraints |
|---|---|---|
| `datasets` | `id`, `name` (`paysim` \| `elliptic`), `version_hash`, `sample_config_json`, `row_count`, `fraud_count`, `created_at` | Tracks ingested datasets and DVC/sample provenance. |
| `accounts` | `id`, `dataset_id`, `account_key` (unique with `dataset_id`), `account_type` (`CUSTOMER` \| `MERCHANT` \| `UNKNOWN`), `first_seen_step`, `last_seen_step`, `latest_risk_tier` | Canonical node registry for accounts; stores summary metadata only (never future-leaking totals during scoring). |
| `transactions` | `id`, `idempotency_key` (UNIQUE), `dataset_id`, `external_tx_ref`, `step_ts`, `tx_seq`, `tx_type`, `amount`, `orig_account_id`, `dest_account_id`, `old_balance_orig`, `new_balance_orig`, `old_balance_dest`, `new_balance_dest`, `ground_truth_label` (nullable), `is_legacy_flagged`, `is_replay`, `is_synthetic`, `replay_session_id`, `created_at` | Immutable transaction ledger. Index on `(dataset_id, step_ts, tx_seq)`, `orig_account_id`, `dest_account_id`. |
| `transaction_features` | `id`, `transaction_id` (UNIQUE FK), `feature_schema_version`, `features_json`, `computed_at` | Stores exact point-in-time feature vector used at inference/training for zero-skew reproducibility and drift comparison. |
| `account_graph_metrics` | `id`, `account_id`, `as_of_step`, `as_of_tx_seq`, `in_degree`, `out_degree`, `pagerank`, `component_id`, `component_size`, `community_id`, `cycle_count_bounded`, `ego_density_2hop`, `graph_risk_score` | Point-in-time graph snapshot metrics for an account prior to/at a given step. |
| `model_versions` | `id`, `name`, `algorithm` (`lr` \| `rf` \| `xgb` \| `lgbm` \| `isoforest` \| `combined`), `approach_tag` (`A` \| `B` \| `C` \| `D`), `dataset_name`, `mlflow_run_id`, `mlflow_version`, `artifact_path`, `feature_schema_version`, `hyperparams_json`, `calibration_method`, `threshold_config_json`, `status` (`candidate` \| `champion` \| `archived` \| `rejected`), `promoted_at`, `created_at` | Registry mirror for fast querying and atomic Champion/Rollback switching. |
| `risk_assessments` | `id`, `transaction_id`, `model_version_id`, `supervised_score`, `anomaly_score`, `graph_score`, `behavioral_score`, `combined_score`, `risk_tier` (`LOW` \| `MEDIUM` \| `HIGH` \| `CRITICAL`), `uncertainty_score`, `uncertainty_reason`, `evidence_json`, `inference_latency_ms`, `assessed_at` | Full breakdown of risk indicators per scored transaction. |
| `explanations` | `id`, `risk_assessment_id` (UNIQUE FK), `shap_base_value`, `shap_values_json`, `top_contributors_json`, `subgraph_json`, `narrative_text`, `created_at` | Persisted SHAP attributions, local graph evidence, and human-readable narrative. |
| `alerts` | `id`, `risk_assessment_id`, `transaction_id`, `severity`, `status` (`open` \| `acknowledged` \| `in_review` \| `resolved_suspicious` \| `resolved_false_positive`), `assigned_to_user_id`, `created_at`, `updated_at` | Alert triage queue generated when `risk_tier` meets alert threshold. |
| `cases` | `id`, `case_number` (UNIQUE), `title`, `status` (`open` \| `investigating` \| `pending_review` \| `closed`), `disposition` (`confirmed_suspicious` \| `false_positive` \| `escalated` \| `insufficient_evidence` \| `null`), `lead_investigator_id`, `reviewer_id`, `summary`, `created_at`, `closed_at` | Case management records requiring human review before closure. |
| `case_alerts` | `case_id`, `alert_id` (composite PK) | Many-to-many grouping of alerts into investigation cases. |
| `case_notes` | `id`, `case_id`, `author_id`, `note_text`, `created_at` | Chronological investigator notes. |
| `benchmark_runs` | `id`, `run_name`, `dataset_name`, `split_config_json`, `approach` (`A` \| `B` \| `C` \| `D`), `model_name`, `pr_auc`, `roc_auc`, `precision`, `recall`, `f1`, `fpr`, `brier_score`, `cost_loss`, `confusion_matrix_json`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `report_path`, `executed_at` | Stores actual measured benchmark metrics from executed runs (never mocked). |
| `drift_reports` | `id`, `dataset_name`, `model_version_id`, `reference_window`, `current_window`, `drift_detected`, `drifted_feature_count`, `share_drifted_features`, `prediction_drift_score`, `report_json`, `html_report_path`, `created_at` | Evidently drift check history. |
| `retraining_runs` | `id`, `trigger_type` (`manual` \| `scheduled` \| `drift_alert`), `challenger_model_id`, `champion_model_id`, `gate_passed`, `gate_details_json`, `action_taken` (`promoted` \| `rejected` \| `awaiting_approval`), `created_at` | Tracks retraining, Champion–Challenger evaluation, and gate outcomes. |
| `replay_sessions` | `id`, `dataset_id`, `status` (`running` \| `paused` \| `stopped` \| `completed`), `target_tps`, `batch_size`, `start_step`, `end_step`, `processed_count`, `duplicate_count`, `error_count`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `started_at`, `ended_at` | Tracks reproducible simulation replay state and live telemetry. |
| `users` | `id`, `username` (UNIQUE), `email` (UNIQUE), `password_hash`, `role` (`admin` \| `lead_investigator` \| `analyst` \| `ml_engineer` \| `auditor`), `is_active`, `created_at` | Authenticated platform users. |
| `audit_logs` | `id`, `actor_user_id`, `actor_role`, `action`, `resource_type`, `resource_id`, `details_json`, `ip_address`, `created_at` | Append-only audit trail for auth, case dispositions, model promotions/rollbacks, and settings changes. |

---

## 3. Graph Representation Model

### 3.1 PaySim Directed Account Graph
- **Nodes:** Accounts (`nameOrig`, `nameDest`) with attributes `account_type` (`C`/`M`), `first_seen_step`.
- **Edges:** Directed timestamped transactions `(orig -> dest)` carrying `tx_id`, `step_ts`, `tx_seq`, `amount`, `tx_type`. Stored in a `MultiDiGraph` (for raw multi-edge history) and projected into a time-windowed weighted `DiGraph` (sum of amounts, count of transfers, min/max step) for fast centrality, PageRank, community detection, and cycle analysis.
- **Temporal Invariant:** When scoring transaction $e_t$ at $(step_t, seq_t)$, the graph query **excludes** $e_t$ and all edges with $(step, seq) > (step_t, seq_t)$.

### 3.2 Elliptic Transaction DAG
- **Nodes:** Bitcoin `txId` with `time_step` (`1..49`) and 166 anonymized features.
- **Edges:** Directed payment flows `(txId1 -> txId2)`.
- **Temporal Invariant:** Graph metrics for step $s$ are computed strictly on subgraph $G_{\le s}$ where all included nodes have `time_step <= s`.
