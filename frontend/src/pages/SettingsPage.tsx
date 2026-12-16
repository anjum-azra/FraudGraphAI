import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { UserPlus } from "lucide-react";
import { useState, type FormEvent } from "react";
import { apiClient, ApiClientError } from "../api/client";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { useAuth } from "../context/AuthContext";
import type { UserRole } from "../types/api";

const ROLES: UserRole[] = [
  "analyst",
  "lead_investigator",
  "ml_engineer",
  "auditor",
  "admin",
];

export function SettingsPage() {
  const { user } = useAuth();
  const queryClient = useQueryClient();
  const isAdmin = user?.role === "admin";

  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("analyst");
  const [createMessage, setCreateMessage] = useState<string | null>(null);
  const [createError, setCreateError] = useState<string | null>(null);

  const usersQuery = useQuery({
    queryKey: ["users"],
    queryFn: ({ signal }) => apiClient.listUsers({ limit: 50, offset: 0 }, signal),
    enabled: isAdmin,
  });

  const createUserMutation = useMutation({
    mutationFn: () =>
      apiClient.createUser({
        username: username.trim(),
        email: email.trim(),
        password,
        role,
      }),
    onSuccess: (created) => {
      setCreateMessage(`Created user '${created.username}' with role '${created.role}'.`);
      setCreateError(null);
      setUsername("");
      setEmail("");
      setPassword("");
      void queryClient.invalidateQueries({ queryKey: ["users"] });
    },
    onError: (err) => {
      setCreateMessage(null);
      setCreateError(err instanceof ApiClientError ? err.message : "Failed to create user.");
    },
  });

  function handleCreateSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setCreateError(null);
    setCreateMessage(null);
    createUserMutation.mutate();
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <h2 className="text-sm font-semibold text-slate-100">Authenticated Profile</h2>
        <dl className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <dt className="text-xs text-slate-400">Username</dt>
            <dd className="mt-1 font-mono text-sm text-slate-100">{user?.username}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">Email</dt>
            <dd className="mt-1 text-sm text-slate-100">{user?.email}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">Assigned Role</dt>
            <dd className="mt-1 font-mono text-sm uppercase text-blue-300">{user?.role}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">Session Security</dt>
            <dd className="mt-1 text-xs text-emerald-300">
              JWT Bearer + HttpOnly Refresh Cookie + CSRF
            </dd>
          </div>
        </dl>
      </section>

      {isAdmin && (
        <section className="grid gap-6 lg:grid-cols-3">
          <form
            onSubmit={handleCreateSubmit}
            className="rounded-xl border border-slate-800 bg-navy-900 p-5"
          >
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <UserPlus className="h-4 w-4 text-blue-400" />
              Create Platform User
            </h3>
            {createMessage && (
              <p className="mt-3 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-300">
                {createMessage}
              </p>
            )}
            {createError && (
              <p className="mt-3 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 text-xs text-rose-300">
                {createError}
              </p>
            )}
            <div className="mt-4 space-y-3">
              <input
                type="text"
                required
                placeholder="Username (>= 3 chars)"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100"
              />
              <input
                type="email"
                required
                placeholder="Email address"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100"
              />
              <input
                type="password"
                required
                placeholder="Password (>= 10 chars)"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100"
              />
              <select
                value={role}
                onChange={(e) => setRole(e.target.value as UserRole)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100"
              >
                {ROLES.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
              <button
                type="submit"
                disabled={createUserMutation.isPending}
                className="w-full rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-60"
              >
                {createUserMutation.isPending ? "Creating..." : "Create User"}
              </button>
            </div>
          </form>

          <div className="rounded-xl border border-slate-800 bg-navy-900 p-5 lg:col-span-2">
            <h3 className="text-sm font-semibold text-slate-100">Registered Users</h3>
            <div className="mt-4">
              {usersQuery.isLoading ? (
                <LoadingState label="Loading users..." />
              ) : usersQuery.isError ? (
                <ErrorState
                  message={usersQuery.error.message}
                  onRetry={() => void usersQuery.refetch()}
                />
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2 pr-3 font-medium">Username</th>
                        <th className="py-2 pr-3 font-medium">Email</th>
                        <th className="py-2 pr-3 font-medium">Role</th>
                        <th className="py-2 font-medium">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {(usersQuery.data?.items ?? []).map((u) => (
                        <tr key={u.id}>
                          <td className="py-2.5 pr-3 font-mono text-slate-200">{u.username}</td>
                          <td className="py-2.5 pr-3 text-slate-400">{u.email}</td>
                          <td className="py-2.5 pr-3 font-mono text-blue-300">{u.role}</td>
                          <td className="py-2.5">
                            <span
                              className={`rounded-full px-2 py-0.5 text-[11px] ${
                                u.is_active
                                  ? "bg-emerald-950/60 text-emerald-300"
                                  : "bg-slate-800 text-slate-400"
                              }`}
                            >
                              {u.is_active ? "active" : "disabled"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
