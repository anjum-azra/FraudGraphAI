import { Compass } from "lucide-react";
import { Link } from "react-router-dom";

export function NotFoundPage() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-navy-950 px-4">
      <div className="max-w-md rounded-2xl border border-slate-800 bg-navy-900 p-8 text-center">
        <Compass className="mx-auto h-10 w-10 text-blue-400" />
        <h1 className="mt-4 text-lg font-semibold text-slate-100">Page Not Found (404)</h1>
        <p className="mt-2 text-sm text-slate-400">
          The requested route does not exist or belongs to a future FraudGraph AI module.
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
