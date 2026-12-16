import { useQuery } from "@tanstack/react-query";
import { ChevronDown, LogOut, Menu, ShieldCheck, UserCircle2, Wifi, WifiOff } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { apiClient } from "../api/client";
import { useAuth } from "../context/AuthContext";

export function TopBar({
  title,
  onOpenSidebar,
}: {
  title: string;
  onOpenSidebar: () => void;
}) {
  const { user, logout, backendReachable } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);

  const readinessQuery = useQuery({
    queryKey: ["backend-readiness"],
    queryFn: ({ signal }) => apiClient.getReadiness(signal),
    refetchInterval: 30_000,
    retry: 1,
  });

  const isConnected =
    backendReachable && !readinessQuery.isError && readinessQuery.data?.status === "ready";
  const dbDialect = readinessQuery.data?.checks?.database?.dialect;

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-slate-800/90 bg-navy-900/80 px-4 backdrop-blur lg:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-4 w-4" />
        </button>
        <h1 className="text-base font-semibold text-slate-100">{title}</h1>
      </div>

      <div className="flex items-center gap-3">
        <div
          data-testid="connectivity-indicator"
          className={`hidden items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium sm:inline-flex ${
            isConnected
              ? "border-emerald-500/30 bg-emerald-950/30 text-emerald-300"
              : "border-rose-500/30 bg-rose-950/30 text-rose-300"
          }`}
        >
          {isConnected ? (
            <>
              <Wifi className="h-3.5 w-3.5 text-emerald-400" />
              <span>Connected{dbDialect ? ` (${dbDialect})` : ""}</span>
            </>
          ) : (
            <>
              <WifiOff className="h-3.5 w-3.5 text-rose-400" />
              <span>Disconnected</span>
            </>
          )}
        </div>

        {user && (
          <div className="relative">
            <button
              type="button"
              onClick={() => setMenuOpen((prev) => !prev)}
              className="flex items-center gap-2 rounded-lg border border-slate-800 bg-navy-850 px-3 py-1.5 text-sm text-slate-200 transition hover:border-slate-700"
            >
              <UserCircle2 className="h-4 w-4 text-blue-400" />
              <span className="hidden font-medium sm:inline">{user.username}</span>
              <span className="rounded bg-blue-600/20 px-1.5 py-0.5 text-[11px] font-medium uppercase text-blue-300">
                {user.role}
              </span>
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
            </button>

            {menuOpen && (
              <div className="absolute right-0 z-50 mt-2 w-56 rounded-xl border border-slate-800 bg-navy-900 p-1.5 shadow-xl">
                <div className="border-b border-slate-800 px-3 py-2">
                  <p className="text-xs font-medium text-slate-200">{user.username}</p>
                  <p className="truncate text-[11px] text-slate-400">{user.email}</p>
                </div>
                <Link
                  to="/settings"
                  onClick={() => setMenuOpen(false)}
                  className="mt-1 flex items-center gap-2 rounded-lg px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  <ShieldCheck className="h-3.5 w-3.5 text-blue-400" />
                  Profile & Security
                </Link>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    void logout();
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs text-rose-300 hover:bg-rose-950/40"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  Sign out
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  );
}
