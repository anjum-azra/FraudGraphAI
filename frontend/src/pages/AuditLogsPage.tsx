import { useQuery } from "@tanstack/react-query";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";

export function AuditLogsPage() {
  const logsQuery = useQuery({
    queryKey: ["audit-logs"],
    queryFn: ({ signal }) => apiClient.listAuditLogs({ limit: 50, offset: 0 }, signal),
  });

  if (logsQuery.isLoading) {
    return <LoadingState label="Loading security audit trail..." />;
  }

  if (logsQuery.isError) {
    return (
      <ErrorState
        title="Unable to load audit logs"
        message={logsQuery.error.message}
        onRetry={() => void logsQuery.refetch()}
      />
    );
  }

  const logs = logsQuery.data?.items ?? [];

  if (logs.length === 0) {
    return (
      <EmptyState
        title="No audit events recorded yet"
        description="Authentication, user administration, and authorization events will appear here."
      />
    );
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900">
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Immutable Audit Trail</h2>
          <p className="text-xs text-slate-400">
            Showing {logs.length} of {logsQuery.data?.total ?? logs.length} recorded events
          </p>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-navy-950/60 text-slate-400">
            <tr>
              <th className="px-4 py-3 font-medium">Timestamp (UTC)</th>
              <th className="px-4 py-3 font-medium">Action</th>
              <th className="px-4 py-3 font-medium">Actor</th>
              <th className="px-4 py-3 font-medium">Outcome</th>
              <th className="px-4 py-3 font-medium">Resource</th>
              <th className="px-4 py-3 font-medium">Request ID</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {logs.map((entry) => (
              <tr key={entry.id} className="hover:bg-slate-800/30">
                <td className="whitespace-nowrap px-4 py-3 font-mono text-slate-300">
                  {new Date(entry.created_at).toISOString()}
                </td>
                <td className="px-4 py-3 font-mono text-blue-300">{entry.action}</td>
                <td className="px-4 py-3 text-slate-200">
                  {entry.actor_username ?? "anonymous"}
                  {entry.actor_role && (
                    <span className="ml-1.5 text-[11px] text-slate-500">({entry.actor_role})</span>
                  )}
                </td>
                <td className="px-4 py-3">
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                      entry.outcome === "success"
                        ? "bg-emerald-950/60 text-emerald-300"
                        : "bg-rose-950/60 text-rose-300"
                    }`}
                  >
                    {entry.outcome}
                  </span>
                </td>
                <td className="px-4 py-3 font-mono text-slate-400">
                  {entry.resource_type}
                  {entry.resource_id ? `:${entry.resource_id.slice(0, 12)}` : ""}
                </td>
                <td className="px-4 py-3 font-mono text-slate-500">
                  {entry.request_id ?? "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
