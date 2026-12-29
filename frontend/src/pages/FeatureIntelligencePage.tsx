import { useQuery } from "@tanstack/react-query";
import { BookOpen, Cpu, Gauge, Layers, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";

export function FeatureIntelligencePage() {
  const [search, setSearch] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<string>("all");

  const statusQuery = useQuery({
    queryKey: ["feature-status"],
    queryFn: ({ signal }) => apiClient.getFeatureStatus(signal),
  });

  const isGenerated = Boolean(statusQuery.data?.generated);

  const summaryQuery = useQuery({
    queryKey: ["feature-summary"],
    queryFn: ({ signal }) => apiClient.getFeatureSummary(signal),
    enabled: isGenerated,
  });
  const groupsQuery = useQuery({
    queryKey: ["feature-groups"],
    queryFn: ({ signal }) => apiClient.getFeatureGroups(signal),
    enabled: isGenerated,
  });
  const qualityQuery = useQuery({
    queryKey: ["feature-quality"],
    queryFn: ({ signal }) => apiClient.getFeatureQuality(signal),
    enabled: isGenerated,
  });
  const benchmarksQuery = useQuery({
    queryKey: ["feature-benchmarks"],
    queryFn: ({ signal }) => apiClient.getFeatureBenchmarks(signal),
    enabled: isGenerated,
  });
  const registryQuery = useQuery({
    queryKey: ["feature-registry"],
    queryFn: ({ signal }) => apiClient.getFeatureRegistry(signal),
    enabled: isGenerated,
  });

  if (statusQuery.isLoading) {
    return <LoadingState label="Checking Module 3 feature engineering status..." />;
  }

  if (statusQuery.isError) {
    return (
      <ErrorState
        title="Unable to check feature engineering status"
        message={statusQuery.error.message}
        onRetry={() => void statusQuery.refetch()}
      />
    );
  }

  const statusData = statusQuery.data;
  if (!statusData) return null;

  if (!statusData.generated) {
    return (
      <EmptyState
        title="Feature engineering artifacts have not been generated yet"
        description="Run `python scripts/generate_features.py --profile lightweight` after Module 2 splits are available to inspect real feature counts, quality diagnostics, and benchmarks."
      />
    );
  }

  const loading =
    summaryQuery.isLoading ||
    groupsQuery.isLoading ||
    qualityQuery.isLoading ||
    benchmarksQuery.isLoading ||
    registryQuery.isLoading;

  if (loading) {
    return <LoadingState label="Loading generated feature artifacts and benchmarks..." />;
  }

  const firstError =
    summaryQuery.error ||
    groupsQuery.error ||
    qualityQuery.error ||
    benchmarksQuery.error ||
    registryQuery.error;

  if (firstError) {
    return (
      <ErrorState
        title="Failed to load feature analytics"
        message={firstError.message}
        onRetry={() => {
          void summaryQuery.refetch();
          void groupsQuery.refetch();
          void qualityQuery.refetch();
          void benchmarksQuery.refetch();
          void registryQuery.refetch();
        }}
      />
    );
  }

  const summary = summaryQuery.data!;
  const groups = groupsQuery.data!;
  const quality = qualityQuery.data!;
  const bench = benchmarksQuery.data!;
  const registry = registryQuery.data!;

  const categories = ["all", ...Object.keys(summary.category_counts)];
  const filteredFeatures = registry.features.filter((f) => {
    const matchesCat = selectedCategory === "all" || f.category === selectedCategory;
    const q = search.trim().toLowerCase();
    const matchesSearch =
      !q || f.name.toLowerCase().includes(q) || f.description.toLowerCase().includes(q);
    return matchesCat && matchesSearch;
  });

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 3 — Feature Intelligence
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-100">
              Point-in-Time Feature Pipeline ({summary.feature_version})
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Causal pre-authorization features fitted strictly on training data (zero model
              training or predictions yet).
            </p>
          </div>
          <span className="rounded-full border border-blue-500/30 bg-blue-950/40 px-3 py-1 font-mono text-xs text-blue-300">
            {summary.profile} · {summary.preprocessing_version}
          </span>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Cpu className="h-4 w-4 text-blue-400" />
            Generated Features
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">{summary.feature_count}</p>
          <p className="mt-1 text-xs text-slate-500">
            {Object.keys(summary.category_counts).length} categories
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Gauge className="h-4 w-4 text-blue-400" />
            Pipeline Throughput
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {bench.throughput_tx_per_second.toLocaleString()} tx/s
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {bench.transactions_processed.toLocaleString()} tx in {bench.execution_duration_seconds}
            s · {bench.peak_traced_memory_mb} MB peak
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            Training Quality
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {Object.keys(quality.missing_value_pct).length} NaN ·{" "}
            {Object.keys(quality.infinite_value_counts).length} Inf
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {quality.constant_features.length} constant · {quality.high_correlation_pairs.length}{" "}
            pairs |r| &ge; 0.95
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Layers className="h-4 w-4 text-amber-400" />
            Cold-Start Prevalence
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {quality.cold_start_stats.origin_cold_start_pct.toFixed(2)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Origin cold-start · {quality.cold_start_stats.destination_cold_start_pct.toFixed(2)}%
            dest cold-start
          </p>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Ablation Feature Groups (Modules 4–6 Ready)
          </h3>
          <div className="mt-4 space-y-2.5">
            {Object.entries(groups.groups).map(([name, grp]) => (
              <div
                key={name}
                className="flex items-center justify-between gap-3 rounded-lg border border-slate-800 bg-navy-950/70 px-3.5 py-2.5 text-xs"
              >
                <div>
                  <p className="font-mono font-medium text-blue-300">{name}</p>
                  <p className="text-[11px] text-slate-400">{grp.description}</p>
                </div>
                <span className="shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
                  {grp.reserved ? "Reserved (M6)" : `${grp.feature_count} feats`}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Sample Training Feature Distributions
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Feature</th>
                  <th className="py-2 pr-3 font-medium">Median</th>
                  <th className="py-2 pr-3 font-medium">Mean</th>
                  <th className="py-2 font-medium">Max</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {Object.entries(quality.sample_numeric_distributions)
                  .slice(0, 8)
                  .map(([fname, stats]) => (
                    <tr key={fname}>
                      <td className="py-2 pr-3 font-mono text-slate-200">{fname}</td>
                      <td className="py-2 pr-3 font-mono text-slate-300">
                        {stats.median.toLocaleString()}
                      </td>
                      <td className="py-2 pr-3 font-mono text-slate-400">
                        {stats.mean.toLocaleString()}
                      </td>
                      <td className="py-2 font-mono text-slate-400">
                        {stats.max.toLocaleString()}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <BookOpen className="h-4 w-4 text-blue-400" />
            Feature Dictionary ({filteredFeatures.length} shown)
          </h3>
          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search feature..."
              className="rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-100"
            />
            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-xs text-slate-100"
            >
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 max-h-96 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-800 bg-navy-900 text-slate-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Name</th>
                <th className="py-2 pr-3 font-medium">Category</th>
                <th className="py-2 pr-3 font-medium">Window</th>
                <th className="py-2 pr-3 font-medium">Formula</th>
                <th className="py-2 font-medium">Leakage Risk</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filteredFeatures.slice(0, 60).map((item) => (
                <tr key={item.name}>
                  <td className="py-2 pr-3 font-mono text-blue-300">{item.name}</td>
                  <td className="py-2 pr-3 text-slate-300">{item.category}</td>
                  <td className="py-2 pr-3 font-mono text-slate-400">{item.historical_window}</td>
                  <td className="py-2 pr-3 font-mono text-slate-300">{item.formula}</td>
                  <td className="py-2 text-slate-400">{item.leakage_risk}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
