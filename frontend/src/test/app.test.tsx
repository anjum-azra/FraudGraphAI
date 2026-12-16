import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { AppRoutes, createAppQueryClient } from "../App";
import { apiClient } from "../api/client";
import { AuthProvider } from "../context/AuthContext";
import type { SystemInfoResponse, TokenResponse, UserProfile } from "../types/api";

function renderApp(initialPath = "/") {
  const queryClient = createAppQueryClient();
  queryClient.setDefaultOptions({ queries: { retry: false } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[initialPath]}>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const ANALYST_USER: UserProfile = {
  id: "u-1",
  username: "analyst_jane",
  email: "jane@fraudgraph.local",
  role: "analyst",
  is_active: true,
  created_at: "2026-12-16T00:00:00Z",
  updated_at: "2026-12-16T00:00:00Z",
};

const SYSTEM_INFO: SystemInfoResponse = {
  app_name: "FraudGraph AI",
  app_version: "0.1.0",
  environment: "development",
  execution_profile: "lightweight",
  db_dialect: "sqlite",
  available_modules: ["core", "database", "auth", "rbac", "audit_logs"],
  planned_modules: ["ingestion", "features"],
  modules: [
    { key: "core", name: "Core Infrastructure & Configuration", implemented: true },
    { key: "ingestion", name: "Dataset Ingestion & Replay Simulator (M2)", implemented: false },
  ],
  timestamp: "2026-12-16T00:00:00Z",
};

describe("FraudGraph AI Frontend Foundation", () => {
  it("redirects unauthenticated user from protected route to login and validates form", async () => {
    apiClient.setTokens(null, null);
    renderApp("/");

    expect(await screen.findByRole("button", { name: /sign in/i })).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: /sign in/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /username and password are required/i,
    );
  });

  it("displays error on failed authentication", async () => {
    apiClient.setTokens(null, null);
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: {
            code: "AUTHENTICATION_ERROR",
            message: "Invalid credentials.",
            details: [],
            request_id: "req_1",
          },
        }),
        { status: 401, headers: { "Content-Type": "application/json" } },
      ),
    );

    renderApp("/login");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "baduser");
    await user.type(screen.getByLabelText(/password/i), "wrongpass123");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid credentials.");
  });

  it("completes login, renders real overview data, blocks unauthorized route, and logs out", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-access-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: ANALYST_USER,
      issued_at: "2026-12-16T00:00:00Z",
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) {
        return new Response(JSON.stringify(loginPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/v1/system/info")) {
        return new Response(JSON.stringify(SYSTEM_INFO), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/ready")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            checks: { database: { status: "up", dialect: "sqlite" } },
            timestamp: "2026-12-16T00:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/workspace/summary")) {
        return new Response(
          JSON.stringify({
            status: "ready",
            role: "analyst",
            available_capabilities: ["session_auth"],
            notice: "Scheduled for Modules 2-8.",
            timestamp: "2026-12-16T00:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/v1/auth/logout")) {
        return new Response(null, { status: 204 });
      }
      return new Response("Not Found", { status: 404 });
    });

    renderApp("/");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByText(/FraudGraph AI Platform Status/i)).toBeInTheDocument();
    expect(screen.getByTestId("connectivity-indicator")).toHaveTextContent(/Connected \(sqlite\)/i);
    expect(screen.getByText(/lightweight/i)).toBeInTheDocument();

    // Audit Logs should not be shown to analyst in sidebar
    expect(screen.queryByRole("link", { name: /audit logs/i })).not.toBeInTheDocument();

    // Sign out
    await user.click(screen.getByRole("button", { name: /analyst_jane/i }));
    await user.click(screen.getByRole("button", { name: /sign out/i }));
    expect(await screen.findByRole("button", { name: /sign in/i })).toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalled();
  });

  it("shows unauthorized page when analyst navigates directly to /audit-logs", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-access-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: ANALYST_USER,
      issued_at: "2026-12-16T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(loginPayload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    renderApp("/audit-logs");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByText(/Access Restricted \(403\)/i)).toBeInTheDocument();
  });

  it("handles loading, API error, and disconnected network state cleanly", async () => {
    apiClient.setTokens(null, null);
    const loginPayload: TokenResponse = {
      access_token: "jwt-access-123",
      token_type: "bearer",
      expires_in: 900,
      csrf_token: "csrf-123",
      user: ANALYST_USER,
      issued_at: "2026-12-16T00:00:00Z",
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/login")) {
        return new Response(JSON.stringify(loginPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new TypeError("Failed to fetch");
    });

    renderApp("/");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/username/i), "analyst_jane");
    await user.type(screen.getByLabelText(/password/i), "AnalystPass!1234");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByTestId("connectivity-indicator")).toHaveTextContent(/Disconnected/i);
    });
    expect(screen.getByText(/Failed to retrieve system metadata/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
  });
});
