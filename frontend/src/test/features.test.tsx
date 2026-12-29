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

function renderFeaturesPage() {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/features"]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Feature Intelligence Page", () => {
  it("shows empty state when features have not been generated yet", async () => {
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
      if (url.endsWith("/api/v1/features/status")) {
        return new Response(
          JSON.stringify({
            feature_version: "v1",
            generated: false,
            available_artifacts: {},
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderFeaturesPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Feature engineering artifacts have not been generated yet/i),
    ).toBeInTheDocument();
  });

  it("renders feature groups, dictionary, quality, and benchmarks when generated", async () => {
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
      if (url.endsWith("/api/v1/features/status")) {
        return new Response(
          JSON.stringify({ feature_version: "v1", generated: true, available_artifacts: {} }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/features/summary")) {
        return new Response(
          JSON.stringify({
            feature_version: "v1",
            feature_count: 106,
            row_counts: { train: 182111, validation: 37515, test: 41485 },
            category_counts: { transaction: 7, rolling: 40 },
            preprocessing_version: "sklearn-ohe-median-scaler-v1",
            profile: "lightweight",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/features/groups")) {
        return new Response(
          JSON.stringify({
            version: "v1",
            groups: {
              A_transaction_baseline: {
                description: "Eligible baseline features",
                feature_count: 17,
                features: ["transaction_amount"],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/features/quality")) {
        return new Response(
          JSON.stringify({
            partition: "train",
            row_count: 182111,
            feature_count: 106,
            missing_value_pct: {},
            infinite_value_counts: {},
            constant_features: [],
            near_constant_features: [],
            duplicate_feature_pairs: [],
            high_correlation_pairs: [],
            cold_start_stats: { origin_cold_start_pct: 99.9, destination_cold_start_pct: 45.0 },
            group_dimensionality: { A_transaction_baseline: 17 },
            sample_numeric_distributions: {
              transaction_amount: {
                min: 0.3,
                median: 74830,
                mean: 178443,
                std: 312262,
                max: 10000000,
              },
            },
            zero_sparsity_pct_top15: {},
            note: "note",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/features/benchmarks")) {
        return new Response(
          JSON.stringify({
            profile: "lightweight",
            feature_version: "v1",
            transactions_processed: 261111,
            split_counts: { train: 182111, validation: 37515, test: 41485 },
            generated_feature_count: 106,
            execution_duration_seconds: 12.3,
            throughput_tx_per_second: 21228.5,
            peak_traced_memory_mb: 140.2,
            state_summary: {},
            output_sizes_mb: {},
            measured_at_utc: "2026-12-28T00:00:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/features/registry")) {
        return new Response(
          JSON.stringify({
            version: "v1",
            feature_count: 1,
            features: [
              {
                name: "transaction_amount",
                category: "transaction",
                description: "Raw amount",
                formula: "max(amount, 0.0)",
                dtype: "float64",
                historical_window: "current_pre_tx",
                leakage_risk: "low_pre_tx",
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderFeaturesPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByText(/A_transaction_baseline/i)).toBeInTheDocument();
    expect(screen.getByText(/106/)).toBeInTheDocument();
    expect(screen.getByText(/99\.90%/)).toBeInTheDocument();
  });
});
