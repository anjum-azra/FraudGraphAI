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
  created_at: "2026-12-28T00:00:00Z",
  updated_at: "2026-12-28T00:00:00Z",
};

function renderModelsPage() {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/models"]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Model Intelligence Page", () => {
  it("shows empty state when models have not been trained yet", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: USER,
      issued_at: "2026-12-28T00:00:00Z",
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
            timestamp: "2026-12-28T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/status")) {
        return new Response(
          JSON.stringify({
            profile: null,
            trained: false,
            available_artifacts: {},
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderModelsPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Supervised ML models have not been trained yet/i),
    ).toBeInTheDocument();
  });

  it("renders trained model comparison, confusion matrices, ablation, and latency when ready", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: USER,
      issued_at: "2026-12-28T00:00:00Z",
    };

    const metricsObj = {
      threshold: 0.42,
      pr_auc: 0.8765,
      pr_auc_definition: "sklearn.metrics.average_precision_score",
      roc_auc: 0.9654,
      precision: 0.85,
      recall: 0.78,
      f1_score: 0.8135,
      accuracy: 0.9997,
      balanced_accuracy: 0.89,
      fpr: 0.0002,
      fnr: 0.22,
      brier_score: 0.001,
      expected_cost_loss: 80.0,
      cost_fp: 1.0,
      cost_fn: 25.0,
      predicted_alerts: 11,
      missed_fraud: 3,
      confusion_matrix: { tp: 9, fp: 2, tn: 41471, fn: 3 },
    };
    const benchObj = {
      batch_rows: 41485,
      batch_duration_ms: 42.0,
      batch_throughput_tx_per_sec: 987738.0,
      single_samples: 200,
      latency_p50_ms: 0.41,
      latency_p95_ms: 0.79,
      latency_p99_ms: 1.05,
    };
    const selectedModel = {
      model_id: "selected_model_v1",
      model_version: "v1",
      source_candidate_id: "lightgbm_weighted_v1",
      model_key: "lightgbm",
      display_name: "LightGBM (Weighted) [sigmoid]",
      imbalance_strategy: "scale_pos_weight=1290.57",
      requires_scaling: false,
      calibration_method: "sigmoid",
      selected_threshold: 0.42,
      training_duration_seconds: 4.1,
      artifact_size_mb: 0.38,
      artifact_sha256: "abc",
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
            timestamp: "2026-12-28T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/status")) {
        return new Response(JSON.stringify({ trained: true, available_artifacts: {} }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/v1/models/comparison")) {
        return new Response(
          JSON.stringify({
            dataset_version: "paysim-lightweight",
            feature_version: "v1",
            selection_criterion: "Highest validation PR-AUC",
            selected_candidate_id: "lightgbm_weighted_v1",
            selected_model: selectedModel,
            models: [
              {
                model_id: "lightgbm_weighted_v1",
                model_key: "lightgbm",
                display_name: "LightGBM (Weighted)",
                imbalance_strategy: "scale_pos_weight=1290.57",
                requires_scaling: false,
                best_params: {},
                training_duration_seconds: 4.1,
                artifact_size_mb: 0.38,
                validation_metrics: metricsObj,
                inference_benchmark: benchObj,
              },
            ],
            validation_curves: {
              "LightGBM (Weighted)": {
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
            test_curves: { pr_curve: [], roc_curve: [] },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/evaluation")) {
        return new Response(
          JSON.stringify({
            selected_model_id: "selected_model_v1",
            selected_candidate_id: "lightgbm_weighted_v1",
            calibration: {
              best_method: "sigmoid",
              selection_criterion: "Lowest Brier",
              methods: {
                sigmoid: {
                  brier_score: 0.001,
                  mean_abs_calibration_error: 0.002,
                  mean_predicted_prob: 0.001,
                  observed_positive_rate: 0.0004,
                  reliability_bins: [
                    { mean_predicted: 0.1, fraction_positive: 0.1 },
                    { mean_predicted: 0.9, fraction_positive: 0.85 },
                  ],
                },
              },
              note: "Simulated PaySim note.",
            },
            error_analysis: {
              validation: {
                split: "validation",
                threshold: 0.42,
                total_rows: 37515,
                tp_count: 10,
                fp_count: 2,
                fn_count: 4,
                fp_mean_prob: 0.5,
                fn_mean_prob: 0.2,
                by_transaction_type: [],
                by_amount_bucket: [],
                cold_start_breakdown: {},
                limitations: ["PaySim simulated limitation."],
              },
              test: {
                split: "test",
                threshold: 0.42,
                total_rows: 41485,
                tp_count: 9,
                fp_count: 2,
                fn_count: 3,
                fp_mean_prob: 0.5,
                fn_mean_prob: 0.2,
                by_transaction_type: [
                  { type: "TRANSFER", total: 4000, actual_fraud: 7, tp: 5, fp: 1, fn: 2 },
                ],
                by_amount_bucket: [],
                cold_start_breakdown: {},
                limitations: ["PaySim simulated limitation."],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/threshold-analysis")) {
        const pt = {
          threshold: 0.42,
          precision: 0.85,
          recall: 0.78,
          f1_score: 0.8135,
          fpr: 0.0002,
          predicted_alerts: 11,
          missed_fraud: 3,
          expected_cost_loss: 80.0,
        };
        return new Response(
          JSON.stringify({
            selection_policy: "Min cost",
            cost_fp: 1.0,
            cost_fn: 25.0,
            selected_threshold: 0.42,
            selected_validation_metrics: pt,
            best_f1_threshold: 0.42,
            best_f1_validation_metrics: pt,
            default_05_validation_metrics: pt,
            sweep: [pt, { ...pt, threshold: 0.8 }],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/ablation")) {
        return new Response(
          JSON.stringify({
            base_model: "lightgbm",
            groups: [
              {
                group_name: "A_transaction_baseline",
                base_model: "lightgbm",
                feature_count: 17,
                training_duration_seconds: 1.2,
                validation_pr_auc: 0.65,
                validation_roc_auc: 0.91,
                validation_f1: 0.55,
                validation_brier: 0.002,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/models/benchmarks")) {
        return new Response(
          JSON.stringify({
            profile: "lightweight",
            total_pipeline_duration_seconds: 14.5,
            peak_traced_memory_mb: 250.2,
            split_sizes: { train: 182111, validation: 37515, test: 41485 },
            models: [],
            selected_model_test_latency: benchObj,
            figures: [],
            measured_at_utc: "2026-12-28T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderModelsPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Selected Model: LightGBM \(Weighted\) \[sigmoid\]/i),
    ).toBeInTheDocument();
    expect(screen.getByText("A_transaction_baseline")).toBeInTheDocument();
    expect(screen.getByText("PaySim simulated limitation.")).toBeInTheDocument();
  });
});
