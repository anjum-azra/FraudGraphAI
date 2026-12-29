import { useQuery } from "@tanstack/react-query";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  GitBranch,
  Layers,
  ShieldAlert,
  Split,
} from "lucide-react";
import { useState } from "react";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";
import type { TemporalStepPoint } from "../types/api";

function TemporalVolumeChart({ series }: { series: TemporalStepPoint[] }) {
  const [hovered, setHovered] = useState<TemporalStepPoint | null>(null);
  if (series.length === 0) {
    return <p className="text-xs text-slate-400">No temporal step points available.</p>;
  }

  const maxTx = Math.max(...series.map((s) => s.tx_count), 1);
  const displayed = series.slice(0, 120);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>Showing {displayed.length} simulated hourly steps</span>
        {hovered ? (
          <span className="rounded bg-slate-800 px-2.5 py-1 font-mono text-blue-300">
            Step {hovered.step}: {hovered.tx_count.toLocaleString()} tx · {hovered.fraud_count}{" "}
            fraud ({hovered.fraud_rate_pct.toFixed(3)}%)
          </span>
        ) : (
          <span>Hover any bar for step telemetry</span>
        )}
      </div>
      <div
        className="flex h-36 items-end gap-0.5 rounded-lg border border-slate-800 bg-navy-950/70 p-3"
        role="img"
        aria-label="Transaction volume by simulated time step"
      >
        {displayed.map((pt) => {
          const heightPct = Math.max(4, Math.round((pt.tx_count / maxTx) * 100));
          const hasFraud = pt.fraud_count > 0;
          return (
            <button
              key={pt.step}
              type="button"
              onMouseEnter={() => setHovered(pt)}
              onFocus={() => setHovered(pt)}
              style={{ height: `${heightPct}%` }}
              title={`Step ${pt.step}: ${pt.tx_count} tx, ${pt.fraud_count} fraud`}
              className={`min-w-[3px] flex-1 rounded-t transition ${
                hasFraud ? "bg-rose-500/80 hover:bg-rose-400" : "bg-blue-500/75 hover:bg-blue-400"
              }`}
            />
          );
        })}
      </div>
    </div>
  );
}

export function DatasetIntelligencePage() {
  const statusQuery = useQuery({
    queryKey: ["dataset-status"],
    queryFn: ({ signal }) => apiClient.getDatasetStatus(signal),
  });

  const isProcessed = Boolean(statusQuery.data?.processed);

  const summaryQuery = useQuery({
    queryKey: ["dataset-summary"],
    queryFn: ({ signal }) => apiClient.getDatasetSummary(signal),
    enabled: isProcessed,
  });
  const qualityQuery = useQuery({
    queryKey: ["dataset-quality"],
    queryFn: ({ signal }) => apiClient.getDatasetQuality(signal),
    enabled: isProcessed,
  });
  const typesQuery = useQuery({
    queryKey: ["dataset-types"],
    queryFn: ({ signal }) => apiClient.getDatasetTransactionTypes(signal),
    enabled: isProcessed,
  });
  const temporalQuery = useQuery({
    queryKey: ["dataset-temporal"],
    queryFn: ({ signal }) => apiClient.getDatasetTemporalAnalysis(signal),
    enabled: isProcessed,
  });
  const splitsQuery = useQuery({
    queryKey: ["dataset-splits"],
    queryFn: ({ signal }) => apiClient.getDatasetSplits(signal),
    enabled: isProcessed,
  });

  if (statusQuery.isLoading) {
    return <LoadingState label="Checking PaySim dataset processing status..." />;
  }

  if (statusQuery.isError) {
    return (
      <ErrorState
        title="Unable to check dataset status"
        message={statusQuery.error.message}
        onRetry={() => void statusQuery.refetch()}
      />
    );
  }

  const statusData = statusQuery.data;
  if (!statusData) {
    return null;
  }

  if (!statusData.processed) {
    return (
      <div className="space-y-4">
        <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 text-xs text-amber-200">
          <strong className="font-semibold">Synthetic Dataset Disclosure: </strong>
          {statusData.disclosure}
        </div>
        <EmptyState
          title="Dataset has not been processed yet"
          description={
            statusData.raw_dataset_present
              ? "Raw PaySim CSV detected. Run `python scripts/run_module2_pipeline.py --profile lightweight` to generate quality reports, EDA metrics, and chronological splits."
              : "PaySim CSV is not present in data/raw/. Run `python scripts/download_dataset.py` (or place PS_20174392719_1491204439457_log.csv in data/raw/) and then run `python scripts/run_module2_pipeline.py --profile lightweight`."
          }
        />
      </div>
    );
  }

  const anyLoading =
    summaryQuery.isLoading ||
    qualityQuery.isLoading ||
    typesQuery.isLoading ||
    temporalQuery.isLoading ||
    splitsQuery.isLoading;

  if (anyLoading) {
    return <LoadingState label="Loading generated dataset analytics artifacts..." />;
  }

  const firstError =
    summaryQuery.error ||
    qualityQuery.error ||
    typesQuery.error ||
    temporalQuery.error ||
    splitsQuery.error;

  if (firstError) {
    return (
      <ErrorState
        title="Failed to load dataset analytics"
        message={firstError.message}
        onRetry={() => {
          void summaryQuery.refetch();
          void qualityQuery.refetch();
          void typesQuery.refetch();
          void temporalQuery.refetch();
          void splitsQuery.refetch();
        }}
      />
    );
  }

  const summary = summaryQuery.data!;
  const quality = qualityQuery.data!;
  const txTypes = typesQuery.data!;
  const temporal = temporalQuery.data!;
  const splits = splitsQuery.data!;

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 2 — Dataset Intelligence
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-100">{statusData.display_name}</h2>
            <p className="mt-1 text-xs text-amber-300/90">{statusData.disclosure}</p>
          </div>
          <div className="text-right font-mono text-[11px] text-slate-400">
            <p>Profile: {statusData.profile ?? "unknown"}</p>
            <p>
              SHA-256:{" "}
              {statusData.source_sha256 ? `${statusData.source_sha256.slice(0, 16)}...` : "—"}
            </p>
          </div>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Database className="h-4 w-4 text-blue-400" />
            Total Transactions
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {summary.overview.total_transactions.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Steps {summary.overview.step_min}..{summary.overview.step_max} (
            {summary.overview.unique_steps} simulated hrs)
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <ShieldAlert className="h-4 w-4 text-rose-400" />
            Fraud Prevalence
          </div>
          <p className="mt-2 text-xl font-semibold text-rose-300">
            {summary.class_imbalance.fraud_prevalence_pct.toFixed(4)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.class_imbalance.fraud_count.toLocaleString()} fraud · Ratio{" "}
            {summary.class_imbalance.fraud_to_genuine_ratio}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            {quality.validation_passed ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            ) : (
              <AlertCircle className="h-4 w-4 text-rose-400" />
            )}
            Data Quality
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {quality.validation_passed ? "Passed" : `${quality.hard_error_count} Errors`}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {quality.valid_unusual_data.exact_duplicate_rows.toLocaleString()} exact duplicates ·{" "}
            {quality.simulator_behavior.origin_balance_math_mismatch_pct}% sim balance delta
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <GitBranch className="h-4 w-4 text-blue-400" />
            Initial Graph Sample
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {summary.graph_exploration
              ? summary.graph_exploration.unique_nodes.toLocaleString()
              : "—"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.graph_exploration
              ? `${summary.graph_exploration.transaction_edges.toLocaleString()} edges · ${summary.graph_exploration.weakly_connected_components_count.toLocaleString()} WCCs`
              : "Graph summary unavailable"}
          </p>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Layers className="h-4 w-4 text-blue-400" />
            Transaction Type Breakdown & Fraud Rates
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Count</th>
                  <th className="py-2 pr-3 font-medium">Median Amt</th>
                  <th className="py-2 pr-3 font-medium">Fraud</th>
                  <th className="py-2 font-medium">Within-Type Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {txTypes.items.map((row) => (
                  <tr key={row.type}>
                    <td className="py-2.5 pr-3 font-mono text-slate-200">{row.type}</td>
                    <td className="py-2.5 pr-3 text-slate-300">
                      {row.transaction_count.toLocaleString()}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-400">
                      {row.median_amount.toLocaleString()}
                    </td>
                    <td className="py-2.5 pr-3 text-rose-300">
                      {row.fraud_count.toLocaleString()}
                    </td>
                    <td className="py-2.5 font-mono text-slate-200">
                      {row.within_type_fraud_rate_pct.toFixed(4)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Split className="h-4 w-4 text-blue-400" />
            Chronological Train / Validation / Test Splits
          </h3>
          <div className="mt-4 space-y-3">
            {["train", "val", "test"].map((key) => {
              const part = splits.partitions[key];
              if (!part) return null;
              return (
                <div
                  key={key}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-navy-950/70 px-3.5 py-2.5 text-xs"
                >
                  <div>
                    <span className="font-mono font-semibold uppercase text-blue-300">{key}</span>
                    <span className="ml-2 text-slate-400">
                      Steps {part.step_min}..{part.step_max} ({part.unique_steps} steps)
                    </span>
                  </div>
                  <div className="text-right font-mono">
                    <span className="text-slate-200">{part.row_count.toLocaleString()} rows</span>
                    <span className="ml-2 text-rose-300">{part.fraud_count} fraud</span>
                    <span className="ml-2 text-slate-400">
                      ({(part.fraud_rate * 100).toFixed(3)}%)
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="mt-4 rounded-lg border border-slate-800 bg-navy-950/60 p-3 text-xs text-slate-400">
            Amount Quantiles — Median:{" "}
            <span className="font-mono text-slate-200">
              {summary.amount_analysis.median.toLocaleString()}
            </span>{" "}
            · P95:{" "}
            <span className="font-mono text-slate-200">
              {(summary.amount_analysis.quantiles.p95 ?? 0).toLocaleString()}
            </span>{" "}
            · P99:{" "}
            <span className="font-mono text-slate-200">
              {(summary.amount_analysis.quantiles.p99 ?? 0).toLocaleString()}
            </span>{" "}
            · Max:{" "}
            <span className="font-mono text-slate-200">
              {summary.amount_analysis.max.toLocaleString()}
            </span>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <h3 className="text-sm font-semibold text-slate-100">
          Temporal Activity (Simulated Steps)
        </h3>
        <p className="mt-1 text-xs text-slate-400">{temporal.note}</p>
        <div className="mt-4">
          <TemporalVolumeChart series={temporal.series} />
        </div>
      </section>
    </div>
  );
}
