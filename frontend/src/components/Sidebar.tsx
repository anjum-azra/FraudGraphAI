import {
  Activity,
  AlertOctagon,
  BarChart3,
  Briefcase,
  Cpu,
  Database,
  FileSearch,
  GitBranch,
  LayoutDashboard,
  Lock,
  ScrollText,
  Settings,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  UserCheck,
  X,
} from "lucide-react";
import type { ComponentType } from "react";
import { NavLink } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import type { UserRole } from "../types/api";

interface NavItem {
  label: string;
  to?: string;
  icon: ComponentType<{ className?: string }>;
  implemented: boolean;
  allowedRoles?: UserRole[];
}

const NAV_ITEMS: NavItem[] = [
  { label: "Overview", to: "/", icon: LayoutDashboard, implemented: true },
  { label: "Dataset Intelligence", to: "/datasets", icon: Database, implemented: true },
  { label: "Feature Intelligence", to: "/features", icon: Cpu, implemented: true },
  { label: "Transactions", icon: Activity, implemented: false },
  { label: "Fraud Alerts", icon: ShieldAlert, implemented: false },
  { label: "Account Intelligence", icon: UserCheck, implemented: false },
  { label: "Network Graph", to: "/graph", icon: GitBranch, implemented: true },
  { label: "Investigations", icon: FileSearch, implemented: false },
  { label: "Case Management", icon: Briefcase, implemented: false },
  { label: "Model Intelligence", to: "/models", icon: BarChart3, implemented: true },
  { label: "Anomaly Intelligence", to: "/anomaly", icon: Activity, implemented: true },
  { label: "Explainability", icon: Sparkles, implemented: false },
  { label: "Model Monitoring", icon: TrendingUp, implemented: false },
  { label: "Data Drift", icon: AlertOctagon, implemented: false },
  { label: "Benchmarks", icon: BarChart3, implemented: false },
  {
    label: "Audit Logs",
    to: "/audit-logs",
    icon: ScrollText,
    implemented: true,
    allowedRoles: ["auditor", "lead_investigator", "admin"],
  },
  { label: "Settings", to: "/settings", icon: Settings, implemented: true },
];

export function Sidebar({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { user } = useAuth();

  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/70 backdrop-blur-sm lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-slate-800/90 bg-navy-900 transition-transform duration-200 lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-800/90 px-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600/20 text-blue-400 ring-1 ring-blue-500/40">
              <GitBranch className="h-4 w-4" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-slate-100">FraudGraph AI</p>
              <p className="text-[11px] text-slate-400">Risk Intelligence</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200 lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4" aria-label="Primary">
          {NAV_ITEMS.map((item) => {
            if (item.allowedRoles && user && !item.allowedRoles.includes(user.role)) {
              return null;
            }

            const Icon = item.icon;
            if (!item.implemented || !item.to) {
              return (
                <div
                  key={item.label}
                  aria-disabled="true"
                  title="Coming in a future module"
                  className="flex cursor-not-allowed items-center justify-between rounded-lg px-3 py-2 text-xs text-slate-500"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="h-4 w-4 text-slate-600" />
                    <span>{item.label}</span>
                  </span>
                  <span className="inline-flex items-center gap-1 rounded bg-slate-800/70 px-1.5 py-0.5 text-[10px] font-medium text-slate-500">
                    <Lock className="h-2.5 w-2.5" />
                    Future
                  </span>
                </div>
              );
            }

            return (
              <NavLink
                key={item.label}
                to={item.to}
                end={item.to === "/"}
                onClick={onClose}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? "bg-blue-600/15 text-blue-300 ring-1 ring-blue-500/30"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-slate-100"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/90 p-4 text-[11px] text-slate-500">
          Risk scores are investigative indicators only, never proof of criminal activity.
        </div>
      </aside>
    </>
  );
}
