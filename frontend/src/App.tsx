import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AuthProvider } from "./context/AuthContext";
import { AuditLogsPage } from "./pages/AuditLogsPage";
import { AnomalyIntelligencePage } from "./pages/AnomalyIntelligencePage";
import { DatasetIntelligencePage } from "./pages/DatasetIntelligencePage";
import { FeatureIntelligencePage } from "./pages/FeatureIntelligencePage";
import { GraphIntelligencePage } from "./pages/GraphIntelligencePage";
import { LoginPage } from "./pages/LoginPage";
import { ModelIntelligencePage } from "./pages/ModelIntelligencePage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SettingsPage } from "./pages/SettingsPage";
import { UnauthorizedPage } from "./pages/UnauthorizedPage";

export function createAppQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: 1,
        refetchOnWindowFocus: false,
      },
    },
  });
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/unauthorized" element={<UnauthorizedPage />} />

      <Route element={<ProtectedRoute />}>
        <Route element={<AppShell />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/datasets" element={<DatasetIntelligencePage />} />
          <Route path="/features" element={<FeatureIntelligencePage />} />
          <Route path="/models" element={<ModelIntelligencePage />} />
          <Route path="/anomaly" element={<AnomalyIntelligencePage />} />
          <Route path="/graph" element={<GraphIntelligencePage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route
            element={<ProtectedRoute allowedRoles={["auditor", "lead_investigator", "admin"]} />}
          >
            <Route path="/audit-logs" element={<AuditLogsPage />} />
          </Route>
        </Route>
      </Route>

      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}

export function App() {
  const queryClient = createAppQueryClient();
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AuthProvider>
          <AppRoutes />
        </AuthProvider>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
