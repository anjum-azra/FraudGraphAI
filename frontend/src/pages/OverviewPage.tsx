import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Clock, Database, Server, Shield } from "lucide-react";
import { apiClient } from "../api/client";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { useAuth } from "../context/AuthContext";

export function OverviewPage() {
  const { user } = useAuth();

  const systemInfoQuery = useQuery({
    queryKey: ["system-info"],
    queryFn: ({ signal }) => apiClient.getSystemInfo(signal),
  });

  const readinessQuery = useQuery({
    queryKey: ["backend-readiness"],
    queryFn: ({ signal }) => apiClient.getReadiness(signal),
  });

  const canAccessWorkspace =
    user && ["analyst", "lead_investigator", "admin"].includes(user.role);

  const workspaceQuery = useQuery({
    queryKey: ["workspace-summary", user?.id],
    queryFn: ({ signal }) => apiClient.getWorkspaceSummary(signal),
    enabled: Boolean(canAccessWorkspace),
  });

  if (systemInfoQuery.isLoading) {
    return <LoadingState label="Fetching system configuration from backend..." />;
  }

  if (systemInfoQuery.isError) {
    return (
      <ErrorState
        title="Failed to retrieve system metadata"
        message={systemInfoQuery.error.message}
        onRetry={() => {
          void systemInfoQuery.refetch();
          void readinessQuery.refetch();
        }}
      />
    );
  }

  const info = systemInfoQuery.data;
  if (!info) {
    return null;
  }

  const dbCheck = readinessQuery.data?.checks?.database;

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 1 — Core Foundation
            </p>
            <h2 className="mt-1 text-xl font-semibold text-slate-100">
              {info.app_name} Platform Status
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Live backend telemetry. No synthetic or fabricated fraud metrics are displayed prior to
              dataset ingestion and model execution in Modules 2–5.
            </p>
          </div>
          <span className="rounded-full border border-blue-500/30 bg-blue-950/40 px-3 py-1 font-mono text-xs text-blue-300">
            v{info.app_version} · {info.environment}
          </span>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Server className="h-4 w-4 text-blue-400" />
            Execution Profile
          </div>
          <p className="mt-2 text-lg font-semibold capitalize text-slate-100">
            {info.execution_profile}
          </p>
          <p className="mt-1 text-xs text-slate-500">Configured via environment</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Database className="h-4 w-4 text-blue-400" />
            Database Connectivity
          </div>
          <p className="mt-2 text-lg font-semibold uppercase text-slate-100">
            {info.db_dialect}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Readiness:{" "}
            <span className={dbCheck?.status === "up" ? "text-emerald-400" : "text-amber-400"}>
              {dbCheck?.status ?? "checking"}
            </span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Shield className="h-4 w-4 text-blue-400" />
            Active Session Role
          </div>
          <p className="mt-2 text-lg font-semibold uppercase text-slate-100">{user?.role}</p>
          <p className="mt-1 text-xs text-slate-500">Signed in as {user?.username}</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            Implemented Modules
          </div>
          <p className="mt-2 text-lg font-semibold text-slate-100">
            {info.available_modules.length} / {info.modules.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">Active API capabilities</p>
        </div>
      </section>

      {canAccessWorkspace && workspaceQuery.data && (
        <section className="rounded-xl border border-blue-500/20 bg-blue-950/15 p-4 text-xs text-slate-300">
          <span className="font-semibold text-blue-300">Workspace Readiness: </span>
          {workspaceQuery.data.notice}
        </section>
      )}

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <h3 className="text-sm font-semibold text-slate-100">Module Availability Matrix</h3>
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {info.modules.map((mod) => (
            <div
              key={mod.key}
              className="flex items-center justify-between rounded-lg border border-slate-800 bg-navy-950/70 px-3.5 py-2.5"
            >
              <div>
                <p className="text-xs font-medium text-slate-200">{mod.name}</p>
                <p className="font-mono text-[11px] text-slate-500">{mod.key}</p>
              </div>
              {mod.implemented ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-950/50 px-2 py-0.5 text-[11px] font-medium text-emerald-300 ring-1 ring-emerald-500/30">
                  <CheckCircle2 className="h-3 w-3" />
                  Active
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-400">
                  <Clock className="h-3 w-3" />
                  Planned
                </span>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
