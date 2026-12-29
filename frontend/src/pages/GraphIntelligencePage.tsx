import { useQuery } from "@tanstack/react-query";
import cytoscape from "cytoscape";
import {
  Activity,
  GitBranch,
  Layers,
  Maximize2,
  Network,
  Search,
  ShieldAlert,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";
import type { GraphEdgeItem, GraphNodeItem } from "../types/api";

export function GraphIntelligencePage() {
  const [accountInput, setAccountInput] = useState("");
  const [activeAccount, setActiveAccount] = useState<string | null>(null);
  const [hops, setHops] = useState<number>(2);
  const [direction, setDirection] = useState<string>("both");
  const [txTypeFilter, setTxTypeFilter] = useState<string>("");
  const [minAmount, setMinAmount] = useState<string>("0");
  const [stepMin, setStepMin] = useState<string>("");
  const [stepMax, setStepMax] = useState<string>("");
  const [highlightCommunity, setHighlightCommunity] = useState<boolean>(true);
  const [highlightPaths, setHighlightPaths] = useState<boolean>(true);
  const [selectedNode, setSelectedNode] = useState<GraphNodeItem | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeItem | null>(null);

  const cyContainerRef = useRef<HTMLDivElement | null>(null);
  const cyInstanceRef = useRef<cytoscape.Core | null>(null);

  const statusQuery = useQuery({
    queryKey: ["graph-status"],
    queryFn: ({ signal }) => apiClient.getGraphStatus(signal),
  });

  const isReady = Boolean(statusQuery.data?.ready);

  const summaryQuery = useQuery({
    queryKey: ["graph-summary"],
    queryFn: ({ signal }) => apiClient.getGraphSummary(signal),
    enabled: isReady,
  });
  const patternsQuery = useQuery({
    queryKey: ["graph-patterns"],
    queryFn: ({ signal }) => apiClient.getGraphPatterns({ limit: 15, offset: 0 }, signal),
    enabled: isReady,
  });
  const ringsQuery = useQuery({
    queryKey: ["graph-rings"],
    queryFn: ({ signal }) => apiClient.getGraphRings({ limit: 15, offset: 0 }, signal),
    enabled: isReady,
  });
  const comparisonQuery = useQuery({
    queryKey: ["graph-model-comparison"],
    queryFn: ({ signal }) => apiClient.getGraphModelComparison(signal),
    enabled: isReady,
  });
  const benchmarksQuery = useQuery({
    queryKey: ["graph-benchmarks"],
    queryFn: ({ signal }) => apiClient.getGraphBenchmarks(signal),
    enabled: isReady,
  });

  const effectiveAccount = activeAccount ?? summaryQuery.data?.default_sample_account ?? null;

  const investigationQuery = useQuery({
    queryKey: [
      "graph-investigate",
      effectiveAccount,
      hops,
      direction,
      txTypeFilter,
      minAmount,
      stepMin,
      stepMax,
    ],
    queryFn: ({ signal }) =>
      apiClient.investigateAccount(
        effectiveAccount!,
        {
          hops,
          direction,
          tx_type: txTypeFilter || undefined,
          min_amount: Number(minAmount) || 0,
          step_min: stepMin ? Number(stepMin) : undefined,
          step_max: stepMax ? Number(stepMax) : undefined,
        },
        signal,
      ),
    enabled: isReady && Boolean(effectiveAccount),
  });

  const edgeEvidenceQuery = useQuery({
    queryKey: ["graph-evidence", selectedEdge?.tx_id],
    queryFn: ({ signal }) => apiClient.getGraphTransactionEvidence(selectedEdge!.tx_id, signal),
    enabled: Boolean(selectedEdge?.tx_id),
  });

  useEffect(() => {
    const inv = investigationQuery.data;
    const container = cyContainerRef.current;
    if (!inv || !container || inv.nodes.length === 0) {
      return;
    }

    const pathTxSet = new Set<string>();
    if (highlightPaths) {
      inv.chronological_paths.forEach((p) => p.tx_ids.forEach((id) => pathTxSet.add(id)));
    }

    const targetCommId = inv.nodes.find((n) => n.is_target)?.community_id ?? 0;
    const elements: cytoscape.ElementDefinition[] = [
      ...inv.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.id,
          isTarget: n.is_target,
          isFlagged: n.is_flagged_pattern,
          inSameComm: highlightCommunity && targetCommId > 0 && n.community_id === targetCommId,
          rawNode: n,
        },
      })),
      ...inv.edges.map((e) => ({
        data: {
          id: `e-${e.tx_id}`,
          source: e.source,
          target: e.target,
          label: `${e.tx_type} ${e.amount.toLocaleString()}`,
          isOutgoing: e.source === inv.account_id,
          isIncoming: e.target === inv.account_id,
          isOnPath: pathTxSet.has(e.tx_id),
          rawEdge: e,
        },
      })),
    ];

    try {
      const cy = cytoscape({
        container,
        elements,
        layout: { name: "cose", animate: false },
        style: [
          {
            selector: "node",
            style: {
              "background-color": "#38bdf8",
              label: "data(label)",
              color: "#e2e8f0",
              "font-size": "9px",
              "text-valign": "bottom",
              "text-margin-y": 4,
              width: 24,
              height: 24,
            },
          },
          {
            selector: "node[?inSameComm]",
            style: {
              "border-width": 2,
              "border-color": "#a855f7",
            },
          },
          {
            selector: "node[?isFlagged]",
            style: {
              "background-color": "#f59e0b",
              width: 28,
              height: 28,
            },
          },
          {
            selector: "node[?isTarget]",
            style: {
              "background-color": "#ef4444",
              width: 34,
              height: 34,
              "border-width": 3,
              "border-color": "#ffffff",
            },
          },
          {
            selector: "edge",
            style: {
              width: 1.5,
              "line-color": "#64748b",
              "target-arrow-color": "#64748b",
              "target-arrow-shape": "triangle",
              "curve-style": "bezier",
            },
          },
          {
            selector: "edge[?isOutgoing]",
            style: {
              "line-color": "#f97316",
              "target-arrow-color": "#f97316",
              width: 2.2,
            },
          },
          {
            selector: "edge[?isIncoming]",
            style: {
              "line-color": "#10b981",
              "target-arrow-color": "#10b981",
              width: 2.2,
            },
          },
          {
            selector: "edge[?isOnPath]",
            style: {
              "line-color": "#eab308",
              "target-arrow-color": "#eab308",
              width: 3.5,
            },
          },
        ],
      });

      cy.on("tap", "node", (evt) => {
        const raw = evt.target.data("rawNode") as GraphNodeItem | undefined;
        if (raw) {
          setSelectedNode(raw);
          setSelectedEdge(null);
        }
      });
      cy.on("tap", "edge", (evt) => {
        const raw = evt.target.data("rawEdge") as GraphEdgeItem | undefined;
        if (raw) {
          setSelectedEdge(raw);
          setSelectedNode(null);
        }
      });

      cyInstanceRef.current = cy;
      return () => {
        cy.destroy();
        cyInstanceRef.current = null;
      };
    } catch {
      return undefined;
    }
  }, [investigationQuery.data, highlightCommunity, highlightPaths]);

  if (statusQuery.isLoading) {
    return <LoadingState label="Checking Module 6 temporal graph intelligence status..." />;
  }

  if (statusQuery.isError) {
    return (
      <ErrorState
        title="Unable to check graph intelligence status"
        message={statusQuery.error.message}
        onRetry={() => void statusQuery.refetch()}
      />
    );
  }

  if (!statusQuery.data?.ready) {
    return (
      <EmptyState
        title="Temporal graph intelligence artifacts have not been built yet"
        description="Run `python scripts/build_graph_intelligence.py` to construct the NetworkX MultiDiGraph, Feature Set E, suspicious patterns, ring candidates, and graph ML comparisons."
      />
    );
  }

  if (
    summaryQuery.isLoading ||
    patternsQuery.isLoading ||
    ringsQuery.isLoading ||
    comparisonQuery.isLoading ||
    benchmarksQuery.isLoading
  ) {
    return (
      <LoadingState label="Loading graph topology, pattern candidates, and ML comparison..." />
    );
  }

  const firstError =
    summaryQuery.error ||
    patternsQuery.error ||
    ringsQuery.error ||
    comparisonQuery.error ||
    benchmarksQuery.error;

  if (firstError) {
    return (
      <ErrorState
        title="Failed to load graph intelligence workspace"
        message={firstError.message}
        onRetry={() => {
          void summaryQuery.refetch();
          void patternsQuery.refetch();
          void ringsQuery.refetch();
          void comparisonQuery.refetch();
          void benchmarksQuery.refetch();
        }}
      />
    );
  }

  const summary = summaryQuery.data!;
  const patterns = patternsQuery.data!;
  const rings = ringsQuery.data!;
  const comp = comparisonQuery.data!;
  const bench = benchmarksQuery.data!;
  const inv = investigationQuery.data;

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 6 — Temporal Graph Intelligence & Fraud Ring Discovery
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-100">
              Account Relationship Explorer ({summary.graph_nodes.toLocaleString()} nodes ·{" "}
              {summary.graph_multi_edges.toLocaleString()} tx edges)
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Graph structures and multi-hop paths represent structural transaction connectivity
              only—never verified fund tracing or proof of criminal activity.
            </p>
          </div>
          <span className="rounded-full border border-blue-500/30 bg-blue-950/40 px-3 py-1 font-mono text-xs text-blue-300">
            {summary.profile} · {summary.feature_version} · Set E (
            {summary.total_feature_set_e_count} features)
          </span>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Network className="h-4 w-4 text-blue-400" />
            Temporal MultiDiGraph
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {summary.graph_nodes.toLocaleString()} accounts
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.graph_agg_edges.toLocaleString()} unique links ·{" "}
            {summary.graph_multi_edges.toLocaleString()} tx edges
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            Pattern & Ring Candidates
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {summary.pattern_candidates_count} patterns · {summary.fraud_ring_candidates_count}{" "}
            rings
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Synthetic validation:{" "}
            {bench.synthetic_pattern_tests
              ? `${bench.synthetic_pattern_tests.correctly_detected}/${bench.synthetic_pattern_tests.expected_patterns} passed`
              : "N/A"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Layers className="h-4 w-4 text-emerald-400" />
            Feature Set E Lift (Test)
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {comp.test_pr_auc_delta_c_to_d >= 0 ? "+" : ""}
            {comp.test_pr_auc_delta_c_to_d.toFixed(4)} PR-AUC
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Val delta: {comp.validation_pr_auc_delta_c_to_d >= 0 ? "+" : ""}
            {comp.validation_pr_auc_delta_c_to_d.toFixed(4)} · {comp.base_model}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Activity className="h-4 w-4 text-blue-400" />
            Build & Query Latency
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {bench.sample_investigation_latency_ms.toFixed(2)} ms
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Graph+Features: {bench.graph_feature_build_seconds}s · Index:{" "}
            {bench.graph_index_size_mb} MB
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-[200px] flex-1">
            <label htmlFor="graph-account-search" className="block text-xs text-slate-400">
              Account ID Search
            </label>
            <div className="mt-1 flex gap-2">
              <input
                id="graph-account-search"
                type="text"
                value={accountInput}
                placeholder={effectiveAccount ?? "Enter account ID..."}
                onChange={(e) => setAccountInput(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-100"
              />
              <button
                type="button"
                onClick={() => {
                  if (accountInput.trim()) setActiveAccount(accountInput.trim());
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-500"
              >
                <Search className="h-3.5 w-3.5" /> Explore
              </button>
            </div>
          </div>

          <div>
            <label htmlFor="graph-hops" className="block text-xs text-slate-400">
              Hops
            </label>
            <select
              id="graph-hops"
              value={hops}
              onChange={(e) => setHops(Number(e.target.value))}
              className="mt-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-xs text-slate-100"
            >
              <option value={1}>1 Hop</option>
              <option value={2}>2 Hops</option>
              <option value={3}>3 Hops</option>
            </select>
          </div>

          <div>
            <label htmlFor="graph-direction" className="block text-xs text-slate-400">
              Direction
            </label>
            <select
              id="graph-direction"
              value={direction}
              onChange={(e) => setDirection(e.target.value)}
              className="mt-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-xs text-slate-100"
            >
              <option value="both">Both</option>
              <option value="out">Outgoing</option>
              <option value="in">Incoming</option>
            </select>
          </div>

          <div>
            <label htmlFor="graph-tx-type" className="block text-xs text-slate-400">
              Tx Type
            </label>
            <select
              id="graph-tx-type"
              value={txTypeFilter}
              onChange={(e) => setTxTypeFilter(e.target.value)}
              className="mt-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-xs text-slate-100"
            >
              <option value="">All Types</option>
              <option value="TRANSFER">TRANSFER</option>
              <option value="CASH_OUT">CASH_OUT</option>
              <option value="CASH_IN">CASH_IN</option>
              <option value="PAYMENT">PAYMENT</option>
              <option value="DEBIT">DEBIT</option>
            </select>
          </div>

          <div>
            <label htmlFor="graph-min-amount" className="block text-xs text-slate-400">
              Min Amount
            </label>
            <input
              id="graph-min-amount"
              type="number"
              min={0}
              value={minAmount}
              onChange={(e) => setMinAmount(e.target.value)}
              className="mt-1 w-24 rounded-lg border border-slate-700 bg-navy-950 px-2 py-1.5 text-xs text-slate-100"
            />
          </div>

          <div>
            <label htmlFor="graph-step-min" className="block text-xs text-slate-400">
              Step Range
            </label>
            <div className="mt-1 flex items-center gap-1">
              <input
                id="graph-step-min"
                type="number"
                placeholder="Min"
                value={stepMin}
                onChange={(e) => setStepMin(e.target.value)}
                className="w-16 rounded-lg border border-slate-700 bg-navy-950 px-2 py-1.5 text-xs text-slate-100"
              />
              <input
                type="number"
                placeholder="Max"
                value={stepMax}
                onChange={(e) => setStepMax(e.target.value)}
                className="w-16 rounded-lg border border-slate-700 bg-navy-950 px-2 py-1.5 text-xs text-slate-100"
              />
            </div>
          </div>
        </div>

        <div className="mt-4 grid gap-5 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-t-lg border border-b-0 border-slate-800 bg-navy-950 px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-red-500" /> Target
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Pattern Candidate
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Connected Account
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-orange-500" /> Outgoing
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-emerald-500" /> Incoming
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-yellow-400" /> Chronological Path
                </span>
              </div>

              <div className="flex items-center gap-2">
                <label className="inline-flex items-center gap-1 text-[11px] text-slate-300">
                  <input
                    type="checkbox"
                    checked={highlightCommunity}
                    onChange={(e) => setHighlightCommunity(e.target.checked)}
                  />
                  Community
                </label>
                <label className="inline-flex items-center gap-1 text-[11px] text-slate-300">
                  <input
                    type="checkbox"
                    checked={highlightPaths}
                    onChange={(e) => setHighlightPaths(e.target.checked)}
                  />
                  Paths
                </label>
                <button
                  type="button"
                  title="Zoom In"
                  onClick={() => {
                    const cy = cyInstanceRef.current;
                    if (cy) cy.zoom(cy.zoom() * 1.2);
                  }}
                  className="rounded border border-slate-700 p-1 text-slate-300 hover:bg-slate-800"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Zoom Out"
                  onClick={() => {
                    const cy = cyInstanceRef.current;
                    if (cy) cy.zoom(cy.zoom() * 0.8);
                  }}
                  className="rounded border border-slate-700 p-1 text-slate-300 hover:bg-slate-800"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Fit Graph"
                  onClick={() => {
                    const cy = cyInstanceRef.current;
                    if (cy) cy.fit();
                  }}
                  className="rounded border border-slate-700 p-1 text-slate-300 hover:bg-slate-800"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div
              ref={cyContainerRef}
              data-testid="cytoscape-canvas"
              className="h-[380px] w-full rounded-b-lg border border-slate-800 bg-navy-950"
            />
          </div>

          <div className="space-y-3 rounded-lg border border-slate-800 bg-navy-950/70 p-4 text-xs">
            <h4 className="flex items-center gap-1.5 font-semibold text-slate-100">
              <GitBranch className="h-4 w-4 text-blue-400" />
              Account Investigation Details
            </h4>
            {inv ? (
              <>
                <div className="space-y-1 text-slate-300">
                  <p>
                    Account: <span className="font-mono text-slate-100">{inv.account_id}</span>
                  </p>
                  <p>
                    Graph Signal:{" "}
                    <span className="font-mono text-amber-300">{inv.graph_risk_signal} / 100</span>
                  </p>
                  <p>
                    Nodes / Edges: {inv.nodes.length} / {inv.edges.length} ({inv.query_duration_ms}{" "}
                    ms)
                  </p>
                  <p>
                    In/Out Deg: {inv.relationship_summary.in_degree} /{" "}
                    {inv.relationship_summary.out_degree} · SCC: {inv.relationship_summary.scc_size}
                  </p>
                </div>
                <ul className="list-disc space-y-1 pl-4 text-[11px] text-slate-400">
                  {inv.indicators.map((ind) => (
                    <li key={ind}>{ind}</li>
                  ))}
                </ul>
                {selectedNode && (
                  <div className="rounded border border-slate-800 bg-navy-900 p-2.5 text-[11px]">
                    <p className="font-semibold text-blue-300">Selected Node: {selectedNode.id}</p>
                    <p>
                      Hop {selectedNode.hop_distance} · In {selectedNode.in_degree} / Out{" "}
                      {selectedNode.out_degree}
                    </p>
                    <p>
                      Vol In {selectedNode.in_volume.toLocaleString()} / Out{" "}
                      {selectedNode.out_volume.toLocaleString()}
                    </p>
                    <button
                      type="button"
                      onClick={() => setActiveAccount(selectedNode.id)}
                      className="mt-1.5 rounded bg-slate-800 px-2 py-0.5 text-[10px] text-blue-300 hover:bg-slate-700"
                    >
                      Pivot Center to Node
                    </button>
                  </div>
                )}
                {selectedEdge && (
                  <div className="rounded border border-slate-800 bg-navy-900 p-2.5 text-[11px]">
                    <p className="font-semibold text-amber-300">
                      Selected Tx #{selectedEdge.tx_id} ({selectedEdge.tx_type})
                    </p>
                    <p>
                      {selectedEdge.source} -&gt; {selectedEdge.target} · Step {selectedEdge.step} ·
                      Amt {selectedEdge.amount.toLocaleString()}
                    </p>
                    {edgeEvidenceQuery.data && (
                      <p className="mt-1 text-slate-400">
                        Matched Patterns: {edgeEvidenceQuery.data.matched_patterns.length}
                      </p>
                    )}
                  </div>
                )}
              </>
            ) : (
              <p className="text-slate-400">Loading neighborhood...</p>
            )}
          </div>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Fraud Ring & Suspicious Pattern Candidates
          </h3>
          <div className="mt-3 space-y-2.5">
            {rings.items.slice(0, 6).map((ring) => (
              <div
                key={ring.candidate_id}
                className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-rose-300">{ring.candidate_id}</span>
                  <span className="text-[11px] text-slate-400">
                    {ring.account_count} accounts · {ring.supporting_tx_count} tx · density{" "}
                    {ring.density}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Patterns: {ring.structural_patterns.join(", ")} · Steps {ring.step_min}-
                  {ring.step_max}
                </p>
                {ring.accounts[0] && (
                  <button
                    type="button"
                    onClick={() => setActiveAccount(ring.accounts[0])}
                    className="mt-1.5 rounded bg-slate-800 px-2 py-0.5 text-[11px] text-blue-300 hover:bg-slate-700"
                  >
                    Investigate {ring.accounts[0]}
                  </button>
                )}
              </div>
            ))}
            {patterns.items.slice(0, 4).map((pat) => (
              <div
                key={pat.pattern_id}
                className="rounded-lg border border-slate-800 bg-navy-950/40 p-2.5 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-amber-300">
                    {pat.pattern_id} ({pat.pattern_type})
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      if (pat.involved_accounts[0]) setActiveAccount(pat.involved_accounts[0]);
                    }}
                    className="text-[11px] text-blue-400 hover:underline"
                  >
                    Inspect
                  </button>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">{pat.evidence_summary}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Graph-Enhanced ML Comparison (Experiments A–D · {comp.base_model})
          </h3>
          <p className="mt-1 text-xs text-slate-400">{comp.verdict}</p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-2 font-medium">Experiment</th>
                  <th className="py-2 pr-2 font-medium">Cols</th>
                  <th className="py-2 pr-2 font-medium">Val PR-AUC</th>
                  <th className="py-2 pr-2 font-medium">Test PR-AUC</th>
                  <th className="py-2 pr-2 font-medium">Test F1</th>
                  <th className="py-2 font-medium">Inf (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {comp.experiments.map((row) => (
                  <tr key={row.experiment}>
                    <td className="py-2 pr-2 font-medium text-slate-200">{row.experiment}</td>
                    <td className="py-2 pr-2 text-slate-400">{row.feature_count}</td>
                    <td className="py-2 pr-2 font-mono text-blue-300">
                      {row.validation_metrics.pr_auc.toFixed(4)}
                    </td>
                    <td className="py-2 pr-2 font-mono text-emerald-300">
                      {row.test_metrics.pr_auc.toFixed(4)}
                    </td>
                    <td className="py-2 pr-2 font-mono text-slate-300">
                      {row.test_metrics.f1_score.toFixed(4)}
                    </td>
                    <td className="py-2 text-slate-400">{row.avg_inference_ms_per_tx}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="mt-4 list-disc space-y-1 pl-4 text-xs text-slate-400">
            {summary.limitations.map((lim) => (
              <li key={lim}>{lim}</li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
}
