import { ShieldOff } from "lucide-react";
import { Link } from "react-router-dom";

export function UnauthorizedPage() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-navy-950 px-4">
      <div className="max-w-md rounded-2xl border border-slate-800 bg-navy-900 p-8 text-center">
        <ShieldOff className="mx-auto h-10 w-10 text-rose-400" />
        <h1 className="mt-4 text-lg font-semibold text-slate-100">Access Restricted (403)</h1>
        <p className="mt-2 text-sm text-slate-400">
          Your current role does not authorize access to this workspace view.
        </p>
        <Link
          to="/"
          className="mt-6 inline-block rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500"
        >
          Return to Overview
        </Link>
      </div>
    </div>
  );
}
