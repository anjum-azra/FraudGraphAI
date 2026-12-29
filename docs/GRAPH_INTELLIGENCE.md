# Module 6: Temporal Graph Intelligence and Fraud Ring Detection

**Status:** Implemented & Verified on Real PaySim (`lightweight` profile)  
**Primary Graph Engine:** NetworkX (`NetworkXGraphStore` behind `GraphStore` protocol)  
**Frontend Visualization:** Cytoscape.js (`/graph` — Network Graph page)  
**GNN Extension Status:** Reserved future work (not implemented under lightweight CPU profile; documented honestly below)

---

## 1. Beginner-Friendly Conceptual Guide

### 1.1 Why Graphs Matter for Financial Crime Analytics
Traditional tabular models treat every transaction as an isolated row: *"Account A sent \$5,000 at step 7."*  
However, coordinated financial crime networks operate across **relationships**:
- **Fan-In (Mule Collection / Aggregation):** Dozens of distinct accounts funneling funds into one collector account (`A -> X`, `B -> X`, `C -> X`).
- **Fan-Out (Structuring / Smurfing / Dispersion):** One source splitting funds across many receivers (`X -> A`, `X -> B`, `X -> C`).
- **Circular Transfers:** Funds looping back to an originator (`A -> B -> C -> A`).
- **Multi-Hop Rapid Chains:** Funds hopping across intermediaries within narrow time windows (`A -> B -> C -> D` in steps `5 -> 6 -> 6`).
- **Reciprocal Pairs:** Accounts repeatedly sending funds back and forth (`A <-> B`).
- **Pass-Through Accounts:** Accounts whose outgoing volume mirrors a high fraction of incoming volume with short holding times.

### 1.2 MultiDiGraph vs. Aggregated Projections vs. Snapshots
FraudGraph AI separates four distinct graph views inside [graph/store.py](../graph/store.py):
1. **Individual Transaction Graph (`multi_digraph`, `nx.MultiDiGraph`):** Accounts are nodes; **every single transaction** is its own directed edge `(origin, dest, key=tx_id)` storing `tx_id`, `step`, `amount`, and `tx_type`. Repeated transfers between the same pair are never lost.
2. **Aggregated Directed Projection (`agg_digraph`, `nx.DiGraph`):** Collapses multi-edges between `(u, v)` into summary edge weights (`total_amount`, `tx_count`, `first_step`, `last_step`) so path searches (`shortest_path`, SCC, PageRank) stay fast.
3. **Undirected Projection (`undirected_graph`, `nx.Graph`):** Ignores edge direction for Weakly Connected Components (WCC), local clustering coefficients, Jaccard neighbor similarity, and Louvain community detection.
4. **Point-in-Time Historical Snapshots (`HistoricalGraphSnapshot`):** Frozen structural metrics (`pagerank`, `wcc_size`, `scc_size`, `community_size`, `local_clustering`) computed strictly at prior step boundaries (`snapshot_interval_steps: 3`) so scoring a transaction at step `t` never peeks at edges arriving at `>= t`.

### 1.3 Key Graph Algorithms Explained Simply
- **In-Degree / Out-Degree:** How many *distinct counterparties* or *transactions* arrive at vs. leave an account. High in-degree with zero out-degree often reflects a merchant or collection hub.
- **Weighted Degree (Volume):** Sum of money received (`in`) or sent (`out`) strictly before step `t`.
- **PageRank:** Measures structural influence recursively—receiving money from already central accounts raises an account's PageRank more than receiving from peripheral accounts.
- **Weakly Connected Components (WCC):** Groups of accounts reachable from each other ignoring arrow direction.
- **Strongly Connected Components (SCC):** Tight subgraphs where every account can reach every other account *following* directed arrows—an `scc_size >= 2` proves at least one directed cycle exists!
- **Louvain Community Detection:** Partitions dense clusters of accounts that transact much more heavily with each other than with the rest of the network.
- **Bounded Cycle & Path Search:** Searches up to length `4` (capped at `50` hubs) instead of enumerating exponential cycles across `381,249` nodes.

---

## 2. Temporal Anti-Leakage Architecture

For every simulated hourly step $t \in \{1, \dots, 14\}$ on the PaySim lightweight dataset (`261,111` total rows across `train` steps `1..12` = `182,111`, `validation` step `13` = `37,515`, `test` step `14` = `41,485`):

1. **Snapshot Check (before step `t`):** If `(t - 1) - last_snapshot_step >= snapshot_interval_steps` (`3`), `NetworkXGraphStore.compute_snapshot(step=t - 1)` freezes PageRank, WCC, SCC, local clustering, and compact-WCC Louvain community sizes using **only** transactions committed at steps `< t`.
2. **Simultaneous Step Scoring:** All transactions in step `t` extract their `30` graph features (`GRAPH_FEATURE_NAMES`) against the exact same pre-step graph state. Transactions within the same hourly step `t` **cannot see each other** (enforcing zero intra-step order leakage).
3. **Commit Step Edges:** Only *after* step `t` features are extracted are step `t` transactions committed into `multi_digraph`, `agg_digraph`, `undirected_graph`, and O(1) degree/volume trackers.
4. **Sequential Partition Continuity:** Historical graph state carries seamlessly across `Train (1..12) -> Validation (13) -> Test (14)`, just as a production system maintains live historical graph memory up to the moment a new payment arrives.
5. **Scaler Isolation:** A dedicated `RobustScaler` (`artifacts/graph/graph_feature_scaler.joblib`) for the `30` new graph features is fit strictly on `Train` (`182,111` rows) and applied to `Validation` and `Test`. Unscaled and scaled versions of **Feature Set E** (`143` columns = `113` M3 + `30` M6) are persisted under `data/processed/features/v1_graph/`.

---

## 3. Module 6 Graph Feature Dictionary (`30` New Causal Features)

All `30` features below are registered in [data/processed/features/v1_graph/graph_feature_registry.json](../data/processed/features/v1_graph/graph_feature_registry.json) with dtype `float32`, strict `< t` historical window, and `prediction_time_available: true`:

| Group | Count | Feature Names | Meaning & Anti-Leakage Guard |
|---|---|---|---|
| **Node-Level (`graph_node`)** | `12` | `orig_graph_in_degree`, `orig_graph_out_degree`, `orig_graph_total_degree`, `orig_weighted_in_volume`, `orig_weighted_out_volume`, `orig_in_to_out_activity_ratio`, `dest_graph_in_degree`, `dest_graph_out_degree`, `dest_graph_total_degree`, `dest_weighted_in_volume`, `dest_weighted_out_volume`, `graph_reciprocal_relationship_count` | Cumulative MultiDiGraph edge counts, volumes, in/out activity balance, and bidirectional partner counts strictly before step `t`. |
| **Network & Snapshot (`graph_network`)** | `12` | `orig_pagerank`, `dest_pagerank`, `orig_wcc_size`, `dest_wcc_size`, `orig_scc_size`, `dest_scc_size`, `orig_local_clustering`, `orig_community_size`, `dest_community_size`, `local_neighborhood_density`, `graph_snapshot_age_steps`, `graph_missing_history_flag` | Snapshot-cached global/community structural signals + `graph_snapshot_age_steps` + cold-start missing history flag. |
| **Relationship (`graph_relationship`)** | `6` | `shared_counterparties_count`, `jaccard_neighbor_similarity`, `reciprocal_tx_exists_flag`, `historical_indirect_2hop_flag`, `cycle_closing_potential_flag`, `historical_shortest_path_bounded` | Undirected common neighbors (bounded by `hub_neighbor_cap=40`), Jaccard overlap, reverse edge existence `dest -> orig`, prior 2-hop indirect bridge `orig -> k -> dest`, cycle-closing check `dest -> ... -> orig`, and bounded directed path length (`<= 3` hops). |

**Total Dimensionality of Feature Set E:** `113` (Module 3 causal features) + `30` (Module 6 causal graph features) = **`143` predictive features**. Excluded columns (`isFraud`, `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`, raw account IDs) never appear in Feature Set E.

---

## 4. Real PaySim Pattern & Fraud Ring Findings (`lightweight` profile)

Across `261,111` PaySim transactions (`381,249` unique accounts, `261,111` directed edges):

### 4.1 Real PaySim Structural Pattern Summary
- **Total Pattern Candidates Detected (`configs/graph.yaml` rules):** `25`
  - `fan_in`: **`25`**
  - `fan_out`: `0`
  - `circular_transfer`: `0`
  - `rapid_multihop`: `0`
  - `reciprocal`: `0`
  - `dense_community`: `0`
  - `pass_through`: `0`
- **Top Structural Fan-In Pattern (`PAT-FANIN-0001`):** Account `C985934102` received transfers from `85` unique origin accounts totaling `7,413,453.54` in PaySim units during step `1`.
- **Fraud Ring Candidates (`rings.json`):** `20` structural community candidates identified via compact WCC Louvain clustering. Top candidate `RING-0006` spans `86` accounts, `85` supporting transactions, total volume `23,121,990.29`, community density `0.0233`, steps `1..14`, flagged for structural `fan_in`.

> [!NOTE]
> **Honest Dataset Observation:** Real PaySim lightweight data (steps `1..14`, `167` total fraud cases) exhibits **star-shaped `fan_in` topologies** (`25` candidates) rather than dense multi-hop circular money-laundering rings (`0` circular cycles or reciprocal pairs meeting thresholds). Module 6 reports this transparently instead of loosening thresholds artificially or claiming PaySim contains complex rings that are absent in the data.

### 4.2 Controlled Synthetic Pattern Suite Validation
Because PaySim lacks dense cycles and ground-truth ring labels, [graph/evaluation.py](../graph/evaluation.py) runs a **strictly separated synthetic structural suite** (`synthetic_pattern_tests.json`) labeled `is_synthetic: true`:
- **Expected Patterns:** `7` (`fan_in`, `fan_out`, `circular_transfer`, `rapid_multihop`, `reciprocal`, `dense_community`, `pass_through`)
- **Correctly Detected:** **`7 / 7`** (`0` missed patterns, `0` false alerts on the disjoint normal transaction community)
- **Execution Time:** `171.631 ms`

---

## 5. Controlled Graph-Enhanced ML Experiments (`Exp A` – `Exp D`)

Using identical chronological PaySim splits (`train=182,111`, `val=37,515`, `test=41,485`), identical cost-optimized threshold protocol (`cost_fp=1.0`, `cost_fn=25.0`, selected on Validation only), and `XGBoost` (`hpo_n_iter=3`, `cv_splits=3`, `random_seed=42`) saved under `artifacts/models_graph/` (leaving Module 4 `artifacts/models/` untouched):

| Experiment | Feature Count | Validation PR-AUC | Validation F1 (Thresh) | Validation Cost | Held-Out Test PR-AUC | Held-Out Test ROC-AUC | Held-Out Test F1 (TP / FP / FN) | Inference (ms/tx) |
|---|---|---|---|---|---|---|---|---|
| **Exp A: Transaction Baseline** | `17` | `0.807799` | `0.774194` (`0.06`) | `55.0` | `0.929243` | `0.999972` | `0.705882` (`12 / 10 / 0`) | `0.1452` |
| **Exp B: Tx + Behavioral** | `105` | `0.846241` | `0.800000` (`0.07`) | `54.0` | `0.925057` | `0.999962` | `0.666667` (`11 / 10 / 1`) | `0.2090` |
| **Exp C: + M3 Relationships** | `113` | `0.846241` | `0.800000` (`0.07`) | `54.0` | `0.925057` | `0.999962` | `0.666667` (`11 / 10 / 1`) | `0.1334` |
| **Exp D: + M6 Graph Features (Set E)** | **`143`** | **`0.851555`** | **`0.827586`** (`0.08`) | **`53.0`** | `0.927033` | `0.999964` | `0.666667` (`11 / 10 / 1`) | `0.2864` |

### Honest Ablation Verdict
- Comparing **Exp D (`Set E`, `143` features)** directly against **Exp C (`113` non-graph features)**:
  - **Validation PR-AUC Delta (`C -> D`):** **`+0.005314`** (`0.846241 -> 0.851555`), cutting validation false positives from `4` to `3` (`F1: 0.800000 -> 0.827586`, `Cost: 54.0 -> 53.0`).
  - **Held-Out Test PR-AUC Delta (`C -> D`):** **`+0.001976`** (`0.925057 -> 0.927033`, Brier `0.000063 -> 0.000059`).
  - **Extra Held-Out Test True Positives (`C -> D`):** **`+0`** (`11/12` detected at validation-frozen thresholds).
- Notice also that **Exp A (`17` transaction features)** happens to reach `0.929243` Test PR-AUC (`12/12` TP at `0.06` threshold) despite substantially weaker Validation PR-AUC (`0.807799`), reflecting the small positive sample counts in chronological `val` (`14` frauds) and `test` (`12` frauds) alongside strong PaySim pre-balance/amount predictors. Graph features improve ranking quality over behavioral/relationship tabular baselines (`Exp B` and `Exp C`), while providing only modest incremental lift because PaySim's simulated fraud rarely forms deep multi-hop topologies.

---

## 6. Performance Benchmarks & Artifact Inventory

Measured end-to-end on Windows CPU (`lightweight` profile):
- **Graph + Causal Feature Set E Construction:** `310.33s`
- **Pattern & Ring Scan (`PaySim` + `Synthetic Suite`):** `60.052s` (`171.631 ms` for synthetic suite)
- **Graph ML Ablation Experiments (`Exp A`–`Exp D`):** `324.44s`
- **Total Pipeline Duration (`scripts/build_graph_intelligence.py`):** `797.957s`
- **Peak Traced Memory:** `2,283.28 MB`
- **Cached Graph Index (`artifacts/graph/graph_snapshot_index.joblib`):** `38.69 MB` (`SHA-256: d1c15cdbb5acf5f78f0d90b4fe2d0d3bdc1fe1b721960f6c8e9112880561f24b`)
- **Warm Investigation Query Latency (`C100708535`, `hops=2`):** `802.19 ms` in pipeline (`283.716 ms` in `scripts/investigate_account.py` after index load)
- **Generated Reports & Visualizations (`reports/graph/`):** `patterns.json`, `rings.json`, `synthetic_pattern_tests.json`, `graph_model_comparison.json`, `graph_benchmarks.json`, and 8 matplotlib PNG charts (`01_graph_degree_distribution.png` through `08_graph_benchmarks_and_latency.png`).

### Authenticated Read-Only API Endpoints (`/api/v1/graph/`)
1. `GET /api/v1/graph/status` — Artifact readiness & metadata availability
2. `GET /api/v1/graph/summary` — Node/edge totals, pattern breakdown, and limitations
3. `GET /api/v1/graph/investigate/{account_id}` — Bounded 1–3 hop neighborhood (`direction`, `step_min`, `step_max`, `tx_type`, `min_amount`, `max_nodes`, `max_edges`)
4. `GET /api/v1/graph/relationships/{account_id}` — Account degree, volume, reciprocity, PageRank, SCC/WCC, and community size
5. `GET /api/v1/graph/patterns` — Paginated pattern candidates (`fan_in`, etc.)
6. `GET /api/v1/graph/rings` — Paginated Louvain ring candidates
7. `GET /api/v1/graph/evidence/{tx_id}` — Causal graph feature snapshot and supporting pattern hits for one transaction
8. `GET /api/v1/graph/feature-registry` — Registered Module 6 graph feature metadata & Set E count
9. `GET /api/v1/graph/model-comparison` — `Exp A`–`Exp D` ablation metrics and honest verdict
10. `GET /api/v1/graph/benchmarks` — Build runtime, traced RAM, index size, and query latency

---

## 7. Real PaySim Investigation Walkthrough (`C100708535` & `PAT-FANIN-0001`)

Observed directly via `scripts/investigate_account.py --hops 2`:
1. **Trigger:** Account `C100708535` is flagged as the default sample account in `artifacts/graph/manifest.json` because it participates in `RING-0006` and `PAT-FANIN-0001`.
2. **Account Relationship Summary:** `in_degree=0`, `out_degree=1`, `out_volume=377,287.80`, `reciprocal_counterparties=0`, `pagerank=1.1e-06`, `scc_size=1`, `wcc_size=86`, `community_size=86`.
3. **2-Hop Neighborhood Expansion:** Expanding `hops=2` (`max_nodes=80`) pulls in `80` accounts and `79` edges centered on collector account `C985934102` (which has `85` distinct incoming senders totaling `7,413,453.54` in step `1`).
4. **Heuristic Graph Signal & Disclaimer:** Returns `graph_risk_signal=25.0 / 100` (heuristic indicator from 1 `fan_in` candidate + large `86`-node community membership) in `283.716 ms`, `chronological_paths_count=0` (meaning no multi-hop `A -> B -> C` chain exits `C985934102`). An analyst sees that `C100708535` merely sent one transfer into a PaySim hub/collector rather than participating in a closed laundering loop—requiring human review rather than automated blocking.

---

## 8. Graph Neural Networks (Future Work) & Known Limitations

1. **GNNs (`GraphSAGE` / `GAT`):** Deliberately deferred to future work. On a lightweight Windows CPU profile with sparse `fan_in` PaySim graphs (`0.064%` overall fraud prevalence and `0` observed multi-hop cycles in steps `1..14`), CPU PyTorch/PyG training would add heavy dependency overhead without validated incremental gain over temporal XGBoost on `Set E`.
2. **Cold Index Load Time:** Deserializing `artifacts/graph/graph_snapshot_index.joblib` (`38.69 MB`, zlib `compress=3` across `381,249` NetworkX nodes) took ~2 minutes cold in CLI execution (`scripts/investigate_account.py`). In FastAPI, `@lru_cache(maxsize=4)` (`_load_cached_graph_bundle`) caches the loaded index in RAM after first request so subsequent UI queries run in `<1s`.
3. **Snapshot Approximation:** `PageRank`, `WCC`, `SCC`, local clustering, and `Louvain` communities update every `3` steps (`snapshot_interval_steps=3`) rather than every single transaction to stay within CPU/RAM budgets.
4. **No Confirmed Laundering Labels:** PaySim provides transaction-level `isFraud` labels only—no ground-truth fraud ring or money-laundering network annotations exist. Structural adjacency never proves verified end-to-end fund tracing.

---

## 9. Reproducible Windows PowerShell Commands

```powershell
# Run complete Module 6 temporal graph pipeline, Feature Set E export, synthetic tests & Exp A..D
.\.venv\Scripts\python.exe scripts/build_graph_intelligence.py

# Inspect a bounded 2-hop neighborhood for a PaySim account
.\.venv\Scripts\python.exe scripts/investigate_account.py --hops 2
.\.venv\Scripts\python.exe scripts/investigate_account.py --account-id C100708535 --hops 2 --direction both

# Run Module 6 unit/integration tests and backend graph API tests
.\.venv\Scripts\python.exe -m pytest tests/graph/test_graph_pipeline.py backend/tests/test_graph_api.py -v
```

---

## 10. 15 Technical & Interview Q&As + 2-Minute Explanation

### 2-Minute Project Explanation
*"In Module 6 of FraudGraph AI, we built a leakage-safe temporal graph intelligence engine on top of NetworkX and integrated it into FastAPI and a Cytoscape.js investigation UI. Every transaction in PaySim is modeled as a timestamped directed edge in a `MultiDiGraph`, alongside an aggregated `DiGraph`, an undirected projection, and step-interval structural snapshots. When processing step $t$, we strictly restrict graph lookups and rolling snapshots to steps $< t$, score all step-$t$ transactions simultaneously, and only commit their edges afterward—preventing both future-edge and intra-step leakage. Using this engine on 261,111 PaySim transactions (381,249 nodes), we extracted 30 causal graph features to build Feature Set E (143 features), ran 7 deterministic structural pattern detectors validated 7/7 on a separated synthetic benchmark, and ran controlled XGBoost ablations (`Exp A`–`Exp D`). Graph features improved Validation PR-AUC by `+0.005314` over non-graph relationship features (`Exp C -> D`) and Test PR-AUC by `+0.001976`, while our UI lets investigators explore bounded 1–3 hop neighborhoods and Louvain ring candidates without ever mistaking structural adjacency for proof of guilt."*

### 15 Interview Q&As
1. **Why use `nx.MultiDiGraph` instead of a plain `nx.DiGraph`?**  
   Because two accounts often transact multiple times at different steps and amounts; a plain `DiGraph` overwrites earlier edges unless aggregated, losing individual `tx_id` evidence.
2. **How do you prevent future leakage when building graph features over chronological streams?**  
   Features at step `t` query only edges committed at `< t` and snapshots frozen at `<= t - 1`. All rows in step `t` are extracted before committing any step `t` edges.
3. **Why freeze intra-step ordering (`same-step isolation`)?**  
   PaySim's `step` only has hourly resolution; assuming row order within an hour reflects exact millisecond sequence could leak same-hour future outcomes.
4. **Why compute `PageRank`, `SCC`, and `Louvain` at step intervals (`snapshot_interval_steps=3`) instead of every transaction?**  
   Global centrality/community algorithms cost $O(V + E)$—running them per transaction on `381k` nodes would require trillions of operations. Interval snapshots keep CPU runtime practical while tracking `graph_snapshot_age_steps`.
5. **What is the difference between a Weakly Connected Component (WCC) and Strongly Connected Component (SCC)?**  
   WCC ignores edge directions; SCC requires mutually directed paths between every node pair (`scc_size >= 2` guarantees a directed cycle).
6. **How do you run Louvain community detection safely on sparse 381k-node graphs?**  
   Running Louvain across disconnected components wastes work; `NetworkXGraphStore` computes WCCs first and runs Louvain only on materialized compact WCC subgraphs (`4 <= size <= 2000`).
7. **Why cap hub neighbors (`hub_neighbor_cap=40`) in `shared_counterparties_count` and `jaccard_neighbor_similarity`?**  
   High-degree merchant/collector hubs would turn naive set intersections into $O(\deg(u) \cdot \deg(v))$ stalls during `261k`-edge scoring.
8. **Why keep the synthetic pattern test suite strictly separated from PaySim metrics?**  
   Synthetic graphs verify rule detector logic (`7/7` topologies) deterministically; mixing synthetic detections into PaySim statistics would misrepresent real dataset prevalence.
9. **Does structural connectivity (`A -> B -> C`) prove funds traveled from `A` to `C`?**  
   No. Unless timestamps are ordered and account balance/fungibility flows are traced, `A -> B` at step `2` and `B -> C` at step `1` cannot move money from `A` to `C`—even chronological chains are indicators, not proof.
10. **What happened when comparing `Exp C` (`113` cols) vs. `Exp D` (`143` cols with graph features)?**  
    Validation PR-AUC rose from `0.846241` to `0.851555` (`+0.005314`) and Held-Out Test PR-AUC rose from `0.925057` to `0.927033` (`+0.001976`), though extra Test TP at frozen threshold was `+0` (`11/12`).
11. **Why were `0` circular transfers detected in PaySim lightweight steps `1..14`?**  
    PaySim primarily generates bipartite/star transfers (`fan_in` collector hubs like `C985934102`), not closed multi-hop laundering loops.
12. **How do you avoid leaking validation/test statistics when normalizing `30` new graph features?**  
    `RobustScaler` fits exclusively on the `182,111`-row Training split and only calls `.transform()` on Validation and Test splits.
13. **Why save graph-enhanced models under `artifacts/models_graph/` instead of overwriting `artifacts/models/`?**  
    Preserves Module 4 baseline models untouched so Module 7 (Risk Scoring) and Model Intelligence comparisons remain reproducible and isolated.
14. **How does FastAPI serve `investigate/{account_id}` quickly without rebuilding the 381k-node graph per HTTP request?**  
    It loads the precomputed `graph_snapshot_index.joblib` once via `@lru_cache(maxsize=4)` keyed on path and `mtime_ns`, serving bounded 1–3 hop queries in milliseconds.
15. **Why defer Graph Neural Networks (`GraphSAGE`/`GAT`) here?**  
    CPU constraints, sparse fraud ring structure in PaySim, and strong tabular+graph XGBoost performance make GNNs unjustifiable complexity for Module 6 under the lightweight profile.
