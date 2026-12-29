import { useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { Sidebar } from "./Sidebar";
import { DisconnectedBanner } from "./StatusStates";
import { TopBar } from "./TopBar";

const ROUTE_TITLES: Record<string, string> = {
  "/": "System Overview",
  "/datasets": "Dataset Intelligence & EDA",
  "/features": "Feature Intelligence & Registry",
  "/models": "Model Intelligence & Evaluation",
  "/anomaly": "Unsupervised Anomaly Intelligence",
  "/graph": "Temporal Graph Intelligence & Fraud Rings",
  "/audit-logs": "Security & Governance Audit Logs",
  "/settings": "User Settings & Access Management",
};

export function AppShell() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const { backendReachable } = useAuth();
  const location = useLocation();
  const title = ROUTE_TITLES[location.pathname] ?? "FraudGraph AI";

  return (
    <div className="flex min-h-screen bg-navy-950 text-slate-100">
      <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar title={title} onOpenSidebar={() => setSidebarOpen(true)} />
        <main className="flex-1 p-4 lg:p-6">
          {!backendReachable && <DisconnectedBanner />}
          <Outlet />
        </main>
      </div>
    </div>
  );
}
