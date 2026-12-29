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

function renderAnomalyPage() {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/anomaly"]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Anomaly Intelligence Page", () => {
  it("shows empty state when anomaly detectors are not trained yet", async () => {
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
      if (url.endsWith("/api/v1/anomaly/status")) {
        return new Response(
          JSON.stringify({ profile: null, trained: false, available_artifacts: {} }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderAnomalyPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Unsupervised anomaly detectors have not been trained yet/i),
    ).toBeInTheDocument();
  });

  it("renders trained anomaly comparison, score distributions, overlap, and limitations", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: USER,
      issued_at: "2026-12-29T00:00:00Z",
    };

    const metricsObj = {
      threshold: 0.985,
      pr_auc: 0.35,
      pr_auc_definition: "sklearn.metrics.average_precision_score",
      roc_auc: 0.88,
      precision: 0.04,
      recall: 0.5,
      f1_score: 0.074,
      accuracy: 0.99,
      balanced_accuracy: 0.745,
      fpr: 0.009,
      fnr: 0.5,
      brier_score: 0.01,
      expected_cost_loss: 500.0,
      cost_fp: 1.0,
      cost_fn: 25.0,
      predicted_alerts: 350,
      missed_fraud: 6,
      confusion_matrix: { tp: 6, fp: 344, tn: 41129, fn: 6 },
    };
    const benchObj = {
      batch_rows: 41485,
      batch_duration_ms: 110.0,
      batch_throughput_tx_per_sec: 377136.0,
      single_samples: 200,
      latency_p50_ms: 1.7,
      latency_p95_ms: 2.8,
      latency_p99_ms: 4.0,
    };
    const selectedDet = {
      detector_id: "selected_anomaly_v1",
      detector_version: "v1",
      source_detector_id: "isolation_forest_v1",
      detector_key: "isolation_forest",
      display_name: "Isolation Forest (Unsupervised)",
      requires_scaling: false,
      selected_threshold: 98.5,
      training_duration_seconds: 1.5,
      artifact_size_mb: 0.45,
      artifact_sha256: "abc",
      normalizer: { train_p99: 98.5 },
      validation_metrics: metricsObj,
      test_metrics: metricsObj,
      inference_benchmark: benchObj,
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
      if (url.endsWith("/api/v1/anomaly/status")) {
        return new Response(JSON.stringify({ trained: true, available_artifacts: {} }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/v1/anomaly/summary")) {
        return new Response(
          JSON.stringify({
            profile: "lightweight",
            dataset_version: "paysim-lightweight",
            feature_version: "v1",
            selected_detector_id: "selected_anomaly_v1",
            selected_candidate_id: "isolation_forest_v1",
            selected_detector: selectedDet,
            split_sizes: { train: 182111, validation: 37515, test: 41485 },
            total_pipeline_duration_seconds: 18.2,
            peak_traced_memory_mb: 220.5,
            limitations: ["Anomaly flags statistical unusualness, not proof of fraud."],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/anomaly/comparison")) {
        return new Response(
          JSON.stringify({
            dataset_version: "paysim-lightweight",
            feature_version: "v1",
            selection_criterion: "Highest validation PR-AUC",
            selected_candidate_id: "isolation_forest_v1",
            selected_detector: selectedDet,
            detectors: [
              {
                detector_id: "isolation_forest_v1",
                detector_key: "isolation_forest",
                display_name: "Isolation Forest (Unsupervised)",
                label_assisted_novelty: false,
                requires_scaling: false,
                train_rows_used: 182111,
                training_duration_seconds: 1.5,
                artifact_size_mb: 0.45,
                default_train_p99_threshold: 98.5,
                validation_metrics: metricsObj,
                inference_benchmark: benchObj,
              },
            ],
            validation_curves: {
              "Isolation Forest (Unsupervised)": {
                pr_curve: [
                  { recall: 0.0, precision: 1.0 },
                  { recall: 1.0, precision: 0.1 },
                ],
                roc_curve: [
                  { fpr: 0.0, tpr: 0.0 },
                  { fpr: 1.0, tpr: 1.0 },
                ],
              },
            },
            feature_group_comparison: [],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/anomaly/distributions")) {
        const s = {
          overall: { count: 100, mean: 20, median: 18, p95: 70, p99: 98.5, max: 100 },
          genuine: { count: 98, mean: 19, median: 17.5, p95: 68, p99: 97, max: 100 },
          fraud: { count: 2, mean: 82, median: 82, p95: 95, p99: 99, max: 99 },
          histogram: [{ bin_start: 0, bin_end: 10, count: 50 }],
        };
        return new Response(
          JSON.stringify({
            detector_id: "selected_anomaly_v1",
            display_name: "Isolation Forest (Unsupervised)",
            score_disclaimer: "Score 90/100 is not a 90% probability of fraud.",
            validation: s,
            test: s,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/anomaly/threshold-analysis")) {
        const row = {
          strategy: "grid",
          threshold_score: 98.5,
          precision: 0.04,
          recall: 0.5,
          f1_score: 0.074,
          fpr: 0.009,
          predicted_alerts: 350,
          alert_rate_pct: 0.84,
          missed_fraud: 6,
          expected_cost_loss: 500,
        };
        return new Response(
          JSON.stringify({
            selection_reason: "Min cost",
            cost_fp: 1,
            cost_fn: 25,
            max_alert_rate_pct: 1.0,
            selected_threshold: 98.5,
            selected_validation_metrics: row,
            capacity_budget_metrics: row,
            best_f1_metrics: row,
            training_percentile_strategies: [row],
            sweep: [row, { ...row, threshold_score: 99.5 }],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/anomaly/supervised-comparison")) {
        const ov = {
          split: "test",
          total_rows: 41485,
          total_fraud: 12,
          detected_by_both: 6,
          detected_only_supervised: 6,
          detected_only_anomaly: 0,
          missed_by_both: 0,
          supervised_alerts: 13,
          anomaly_alerts: 350,
          combined_union_alerts: 357,
          supervised_fp: 1,
          anomaly_fp: 344,
          additional_genuine_fp_from_anomaly: 344,
          additional_alert_volume_pct: 0.83,
          justifies_additional_fp_at_25_to_1_cost: false,
          assessment: "Caught 0 extra fraud.",
        };
        return new Response(
          JSON.stringify({
            supervised_model: { available: true, model_id: "selected_model_v1" },
            anomaly_detector: {
              detector_id: "selected_anomaly_v1",
              display_name: "Isolation Forest (Unsupervised)",
              threshold: 98.5,
            },
            validation: ov,
            test: ov,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/anomaly/evaluation")) {
        return new Response(
          JSON.stringify({
            profile: "lightweight",
            total_pipeline_duration_seconds: 18.2,
            peak_traced_memory_mb: 220.5,
            split_sizes: { train: 182111, validation: 37515, test: 41485 },
            selected_detector: selectedDet,
            validation_breakdown: { by_transaction_type: [], by_step: [] },
            test_breakdown: {
              by_transaction_type: [
                {
                  type: "TRANSFER",
                  total: 3413,
                  flagged_anomalies: 45,
                  anomaly_rate_pct: 1.32,
                  flagged_fraud: 4,
                  flagged_genuine: 41,
                  mean_anomaly_score: 52.0,
                },
              ],
              by_step: [],
            },
            novel_behavior_experiments: {
              is_synthetic: true,
              scenarios: [
                {
                  scenario: "sudden_large_amount_spike",
                  is_synthetic: true,
                  tx_type: "TRANSFER",
                  amount: 950000,
                  raw_anomaly_score: 0.25,
                  normalized_anomaly_score: 99.1,
                  flagged_at_selected_threshold: true,
                  behavioral_indicators: ["High nominal transaction amount observed."],
                },
              ],
            },
            limitations: [],
            figures: [],
            measured_at_utc: "2026-12-29T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderAnomalyPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Selected Detector: Isolation Forest \(Unsupervised\)/i),
    ).toBeInTheDocument();
    expect(screen.getByText("sudden_large_amount_spike")).toBeInTheDocument();
    expect(
      screen.getByText(/Anomaly flags statistical unusualness, not proof of fraud/i),
    ).toBeInTheDocument();
  });
});
