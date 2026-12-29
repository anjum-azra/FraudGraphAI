import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { AppRoutes, createAppQueryClient } from "../App";
import { apiClient } from "../api/client";
import { AuthProvider } from "../context/AuthContext";
import type { TokenResponse, UserProfile } from "../types/api";

const USER: UserProfile = {
  id: "u-1",
  username: "analyst_jane",
  email: "jane@example.com",
  role: "analyst",
  is_active: true,
  created_at: "2026-12-29T00:00:00Z",
  updated_at: "2026-12-29T00:00:00Z",
};

function renderGraphPage() {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/graph"]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Graph Intelligence Page", () => {
  it("shows empty state when graph artifacts have not been built yet", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: USER,
      issued_at: "2026-12-29T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) {
        return new Response(JSON.stringify(loginPayload), { status: 200 });
      }
      if (url.endsWith("/ready")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            checks: { database: { status: "up", dialect: "sqlite" } },
            timestamp: "2026-12-29T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/graph/status")) {
        return new Response(
          JSON.stringify({ profile: null, ready: false, available_artifacts: {} }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderGraphPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Temporal graph intelligence artifacts have not been built yet/i),
    ).toBeInTheDocument();
  });

  it("renders Cytoscape canvas, rings, patterns, and graph ML comparison when ready", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: USER,
      issued_at: "2026-12-29T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) {
        return new Response(JSON.stringify(loginPayload), { status: 200 });
      }
      if (url.endsWith("/ready")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            checks: { database: { status: "up", dialect: "sqlite" } },
            timestamp: "2026-12-29T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/graph/status")) {
        return new Response(JSON.stringify({ ready: true, available_artifacts: {} }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/v1/graph/summary")) {
        return new Response(
          JSON.stringify({
            updated_at_utc: "2026-12-29T00:00:00Z",
            profile: "lightweight",
            dataset_version: "paysim-lightweight",
            feature_version: "v1_graph",
            graph_nodes: 210000,
            graph_agg_edges: 255000,
            graph_multi_edges: 261111,
            new_graph_features_count: 30,
            total_feature_set_e_count: 143,
            pattern_candidates_count: 42,
            pattern_counts_by_type: { fan_in: 12 },
            fraud_ring_candidates_count: 4,
            default_sample_account: "C_HUB_01",
            index_size_mb: 14.2,
            limitations: ["Structural adjacency != proof of fraud."],
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/graph/investigate/")) {
        return new Response(
          JSON.stringify({
            account_id: "C_HUB_01",
            found: true,
            hops: 2,
            direction: "both",
            graph_snapshot_version: "step-14",
            graph_risk_signal: 45.0,
            graph_risk_disclaimer: "Heuristic signal.",
            connectivity_disclaimer: "Connectivity != fund tracing.",
            indicators: ["Appears in fan_in candidate."],
            relationship_summary: {
              in_degree: 5,
              out_degree: 1,
              in_volume: 50000,
              out_volume: 10000,
              reciprocal_counterparties: 0,
              community_size: 6,
              scc_size: 1,
              wcc_size: 6,
              pagerank: 0.0002,
            },
            nodes: [
              {
                id: "C_HUB_01",
                is_target: true,
                hop_distance: 0,
                in_degree: 5,
                out_degree: 1,
                in_volume: 50000,
                out_volume: 10000,
                wcc_size: 6,
                scc_size: 1,
                community_id: 1,
                pagerank: 0.0002,
                is_flagged_pattern: true,
                pattern_types: ["fan_in"],
              },
            ],
            edges: [],
            chronological_paths: [],
            matched_patterns: [],
            supporting_tx_ids: [],
            query_duration_ms: 2.1,
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/graph/patterns")) {
        return new Response(
          JSON.stringify({
            total: 1,
            limit: 15,
            offset: 0,
            items: [
              {
                pattern_id: "PAT-FANIN-0001",
                pattern_type: "fan_in",
                involved_accounts: ["C_HUB_01"],
                supporting_tx_ids: ["10"],
                time_window: { step_min: 1, step_max: 5 },
                pattern_strength: 5,
                evidence_summary: "5 unique senders into C_HUB_01.",
                rule_version: "graph-rules-v1",
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/graph/rings")) {
        return new Response(
          JSON.stringify({
            total: 1,
            limit: 15,
            offset: 0,
            items: [
              {
                candidate_id: "RING-0001",
                account_count: 6,
                supporting_tx_count: 14,
                total_volume: 95000,
                density: 0.45,
                structural_patterns: ["fan_in"],
                step_min: 1,
                step_max: 8,
                supporting_tx_ids: ["10"],
                accounts: ["C_HUB_01"],
                notice: "Structural candidate.",
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/graph/model-comparison")) {
        const m = {
          threshold: 0.4,
          pr_auc: 0.85,
          pr_auc_definition: "average_precision_score",
          roc_auc: 0.96,
          precision: 0.9,
          recall: 0.8,
          f1_score: 0.84,
          accuracy: 0.999,
          balanced_accuracy: 0.9,
          fpr: 0.0001,
          fnr: 0.2,
          brier_score: 0.001,
          expected_cost_loss: 50,
          cost_fp: 1,
          cost_fn: 25,
          predicted_alerts: 11,
          missed_fraud: 2,
          confusion_matrix: { tp: 10, fp: 1, tn: 41472, fn: 2 },
        };
        return new Response(
          JSON.stringify({
            base_model: "xgboost",
            validation_pr_auc_delta_c_to_d: 0.012,
            test_pr_auc_delta_c_to_d: 0.008,
            extra_test_tp_detected: 0,
            verdict: "Measured +0.012 Val PR-AUC lift.",
            experiments: [
              {
                experiment: "Exp D: + M6 Graph Features (Set E)",
                model_id: "exp_d_v1",
                model_key: "xgboost",
                feature_count: 143,
                training_duration_seconds: 8.5,
                avg_inference_ms_per_tx: 0.04,
                selected_threshold: 0.4,
                validation_metrics: m,
                test_metrics: m,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/graph/benchmarks")) {
        return new Response(
          JSON.stringify({
            profile: "lightweight",
            graph_feature_build_seconds: 42.1,
            pattern_detection_seconds: 2.3,
            ml_experiments_seconds: 85.4,
            total_pipeline_duration_seconds: 132.0,
            peak_traced_memory_mb: 640.0,
            sample_investigation_account: "C_HUB_01",
            sample_investigation_latency_ms: 2.1,
            graph_index_size_mb: 14.2,
            synthetic_pattern_tests: {
              is_synthetic: true,
              expected_patterns: 7,
              correctly_detected: 7,
              missed_patterns: [],
              incorrect_normal_detections: 0,
              execution_time_ms: 4.5,
            },
            measured_at_utc: "2026-12-29T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderGraphPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByTestId("cytoscape-canvas")).toBeInTheDocument();
    expect(await screen.findByText("RING-0001")).toBeInTheDocument();
    expect(screen.getByText("Exp D: + M6 Graph Features (Set E)")).toBeInTheDocument();
  });
});
