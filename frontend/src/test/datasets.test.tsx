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

function renderDatasetsPage() {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/datasets"]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Dataset Intelligence Page", () => {
  it("renders empty not-processed message when PaySim has not been processed", async () => {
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
      if (url.endsWith("/api/v1/datasets/status")) {
        return new Response(
          JSON.stringify({
            dataset_name: "paysim",
            display_name: "PaySim Synthetic Mobile Money Transactions",
            source_url: "https://www.kaggle.com/datasets/ealaxi/paysim1",
            is_synthetic: true,
            disclosure:
              "PaySim contains simulated mobile money transactions, not actual private banking records.",
            raw_dataset_present: false,
            processed: false,
            available_artifacts: {},
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderDatasetsPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByText(/Dataset has not been processed yet/i)).toBeInTheDocument();
    expect(screen.getByText(/simulated mobile money transactions/i)).toBeInTheDocument();
  });

  it("renders real dataset analytics when artifacts are processed", async () => {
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
      if (url.endsWith("/api/v1/datasets/status")) {
        return new Response(
          JSON.stringify({
            dataset_name: "paysim",
            display_name: "PaySim Synthetic Mobile Money Transactions",
            source_url: "https://www.kaggle.com/datasets/ealaxi/paysim1",
            is_synthetic: true,
            disclosure:
              "PaySim contains simulated mobile money transactions, not actual private banking records.",
            raw_dataset_present: true,
            processed: true,
            profile: "lightweight",
            source_sha256: "abcdef1234567890",
            retained_rows: 50,
            raw_rows_scanned: 50,
            sampling_method: "contiguous_earliest_time_step_groups",
            ingested_at_utc: "2026-12-28T00:00:00Z",
            available_artifacts: {},
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/datasets/summary")) {
        return new Response(
          JSON.stringify({
            overview: {
              dataset_label: "PaySim (lightweight)",
              total_transactions: 50,
              total_columns: 11,
              memory_usage_mb: 0.1,
              unique_orig_accounts: 10,
              unique_dest_accounts: 5,
              step_min: 1,
              step_max: 10,
              unique_steps: 10,
              missing_values_total: 0,
              duplicate_rows: 0,
              fraudulent_transactions: 6,
              genuine_transactions: 44,
              overall_fraud_rate: 0.12,
              overall_fraud_pct: 12.0,
            },
            class_imbalance: {
              genuine_count: 44,
              fraud_count: 6,
              fraud_to_genuine_ratio: "1:7.3",
              fraud_prevalence_pct: 12.0,
              genuine_pct: 88.0,
              why_accuracy_is_misleading: "imbalance",
            },
            amount_analysis: {
              min: 10,
              max: 15000,
              mean: 1000,
              median: 250,
              std: 500,
              quantiles: { p95: 15000, p99: 15000 },
              high_value_above_p99_count: 0,
              fraud_amount_mean: 15000,
              fraud_amount_median: 15000,
              genuine_amount_mean: 200,
              genuine_amount_median: 100,
            },
            balance_analysis: {},
            graph_exploration: {
              unique_nodes: 15,
              transaction_edges: 50,
              unique_account_relationships: 12,
              repeated_relationship_edges: 38,
              in_degree_distribution: { max: 10 },
              out_degree_distribution: { max: 10 },
              weakly_connected_components_count: 2,
              largest_wcc_size: 10,
              sampling: {},
              interpretation_note: "note",
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/datasets/quality")) {
        return new Response(
          JSON.stringify({
            dataset_label: "PaySim",
            total_rows: 50,
            total_columns: 11,
            validation_passed: true,
            hard_error_count: 0,
            invalid_data: {},
            valid_unusual_data: {
              exact_duplicate_rows: 0,
              exact_duplicate_pct: 0,
              zero_amount_rows: 0,
              zero_amount_pct: 0,
            },
            potential_fraud_indicators: {
              transfer_or_cash_out_rows: 20,
              transfer_or_cash_out_pct: 40,
              full_origin_balance_drain_rows: 6,
              full_origin_balance_drain_pct: 12,
            },
            simulator_behavior: {
              origin_balance_math_mismatch_rows: 0,
              origin_balance_math_mismatch_pct: 0,
              dest_balance_math_mismatch_rows: 0,
              dest_balance_math_mismatch_pct: 0,
              merchant_dest_zero_balance_rows: 10,
              merchant_dest_zero_balance_pct: 20,
              note: "note",
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/datasets/transaction-types")) {
        return new Response(
          JSON.stringify({
            dataset_label: "PaySim",
            items: [
              {
                type: "TRANSFER",
                transaction_count: 10,
                share_of_transactions_pct: 20,
                total_amount: 10000,
                average_amount: 1000,
                median_amount: 500,
                fraud_count: 6,
                within_type_fraud_rate_pct: 60,
                share_of_all_fraud_pct: 100,
                fraudulent_amount_sum: 9000,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/datasets/temporal-analysis")) {
        return new Response(
          JSON.stringify({
            dataset_label: "PaySim",
            note: "Simulated hourly steps",
            step_count: 1,
            peak_volume_step: null,
            peak_fraud_step: null,
            unusual_volume_spike_steps: [],
            series: [
              { step: 1, tx_count: 50, fraud_count: 6, fraud_rate_pct: 12, total_amount: 10000 },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/datasets/splits")) {
        return new Response(
          JSON.stringify({
            dataset_version: "paysim-lightweight",
            source_sha256: "abcdef1234567890",
            created_at_utc: "2026-12-28T00:00:00Z",
            split_config: {},
            time_boundaries: {},
            partitions: {
              train: {
                name: "train",
                row_count: 35,
                row_share: 0.7,
                step_min: 1,
                step_max: 7,
                unique_steps: 7,
                fraud_count: 3,
                genuine_count: 32,
                fraud_rate: 0.0857,
              },
            },
            warnings: [],
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    renderDatasetsPage();
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(
      await screen.findByText(/Transaction Type Breakdown & Fraud Rates/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/TRANSFER/)).toBeInTheDocument();
    expect(screen.getByText(/12\.0000%/)).toBeInTheDocument();
  });
});
