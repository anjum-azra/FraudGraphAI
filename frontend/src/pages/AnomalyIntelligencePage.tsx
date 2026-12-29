import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  FlaskConical,
  GitCompare,
  Layers,
  Radar,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";
import type { AnomalyThresholdRow, ModelCurveSample } from "../types/api";

const COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ec4899"];

function buildPolyline(
  pts: Array<{ x: number; y: number }>,
  width: number,
  height: number,
  pad: number,
): string {
  const iw = width - pad * 2;
  const ih = height - pad * 2;
  return pts
    .map((p) => {
      const cx = pad + Math.min(Math.max(p.x, 0), 1) * iw;
      const cy = height - pad - Math.min(Math.max(p.y, 0), 1) * ih;
      return `${cx.toFixed(1)},${cy.toFixed(1)}`;
    })
    .join(" ");
}

function CurveCard({
  title,
  xLabel,
  yLabel,
  series,
  diagonal,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  series: Array<{ name: string; color: string; points: Array<{ x: number; y: number }> }>;
  diagonal?: boolean;
}) {
  const W = 340;
  const H = 190;
  const P = 28;
  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">{title}</h4>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full">
        <rect
          x={P}
          y={P}
          width={W - P * 2}
          height={H - P * 2}
          fill="#0b1220"
          stroke="#1e293b"
          strokeWidth={1}
        />
        {diagonal && (
          <line
            x1={P}
            y1={H - P}
            x2={W - P}
            y2={P}
            stroke="#475569"
            strokeDasharray="4 4"
            strokeWidth={1}
          />
        )}
        {series.map((s) =>
          s.points.length > 1 ? (
            <polyline
              key={s.name}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              points={buildPolyline(s.points, W, H, P)}
            />
          ) : null,
        )}
        <text x={W / 2} y={H - 4} textAnchor="middle" fill="#94a3b8" fontSize={10}>
          {xLabel}
        </text>
        <text
          x={10}
          y={H / 2}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize={10}
          transform={`rotate(-90 10 ${H / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-400">
        {series.map((s) => (
          <span key={s.name} className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
    </div>
  );
}

function ThresholdAlertChart({
  sweep,
  selectedThreshold,
}: {
  sweep: AnomalyThresholdRow[];
  selectedThreshold: number;
}) {
  const W = 460;
  const H = 190;
  const P = 28;
  const iw = W - P * 2;
  const selX = P + Math.min(Math.max(selectedThreshold / 100, 0), 1) * iw;
  const prPts = sweep.map((s) => ({ x: s.threshold_score / 100, y: s.precision }));
  const recPts = sweep.map((s) => ({ x: s.threshold_score / 100, y: s.recall }));
  const alertPts = sweep.map((s) => ({
    x: s.threshold_score / 100,
    y: Math.min(s.alert_rate_pct / 10.0, 1.0),
  }));

  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
        Threshold Sweep (Precision / Recall / Scaled Alert Rate)
      </h4>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full">
        <rect
          x={P}
          y={P}
          width={W - P * 2}
          height={H - P * 2}
          fill="#0b1220"
          stroke="#1e293b"
          strokeWidth={1}
        />
        <polyline
          fill="none"
          stroke="#3b82f6"
          strokeWidth={2}
          points={buildPolyline(prPts, W, H, P)}
        />
        <polyline
          fill="none"
          stroke="#f43f5e"
          strokeWidth={2}
          points={buildPolyline(recPts, W, H, P)}
        />
        <polyline
          fill="none"
          stroke="#f59e0b"
          strokeWidth={2}
          points={buildPolyline(alertPts, W, H, P)}
        />
        <line x1={selX} y1={P} x2={selX} y2={H - P} stroke="#10b981" strokeDasharray="4 4" />
        <text x={W / 2} y={H - 4} textAnchor="middle" fill="#94a3b8" fontSize={10}>
          Normalized Anomaly Cutoff (Selected: {selectedThreshold})
        </text>
      </svg>
      <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-blue-500" /> Precision
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-rose-500" /> Recall
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-amber-500" /> Alert Volume (capped 10%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-emerald-500" /> Frozen Threshold
        </span>
      </div>
    </div>
  );
}

export function AnomalyIntelligencePage() {
  const statusQuery = useQuery({
    queryKey: ["anomaly-status"],
    queryFn: ({ signal }) => apiClient.getAnomalyStatus(signal),
  });

  const isTrained = Boolean(statusQuery.data?.trained);

  const summaryQuery = useQuery({
    queryKey: ["anomaly-summary"],
    queryFn: ({ signal }) => apiClient.getAnomalySummary(signal),
    enabled: isTrained,
  });
  const comparisonQuery = useQuery({
    queryKey: ["anomaly-comparison"],
    queryFn: ({ signal }) => apiClient.getAnomalyComparison(signal),
    enabled: isTrained,
  });
  const distributionsQuery = useQuery({
    queryKey: ["anomaly-distributions"],
    queryFn: ({ signal }) => apiClient.getAnomalyDistributions(signal),
    enabled: isTrained,
  });
  const thresholdQuery = useQuery({
    queryKey: ["anomaly-threshold"],
    queryFn: ({ signal }) => apiClient.getAnomalyThresholdAnalysis(signal),
    enabled: isTrained,
  });
  const overlapQuery = useQuery({
    queryKey: ["anomaly-overlap"],
    queryFn: ({ signal }) => apiClient.getAnomalySupervisedComparison(signal),
    enabled: isTrained,
  });
  const evaluationQuery = useQuery({
    queryKey: ["anomaly-evaluation"],
    queryFn: ({ signal }) => apiClient.getAnomalyEvaluation(signal),
    enabled: isTrained,
  });

  if (statusQuery.isLoading) {
    return <LoadingState label="Checking Module 5 unsupervised anomaly detector status..." />;
  }

  if (statusQuery.isError) {
    return (
      <ErrorState
        title="Unable to check anomaly detection status"
        message={statusQuery.error.message}
        onRetry={() => void statusQuery.refetch()}
      />
    );
  }

  if (!statusQuery.data?.trained) {
    return (
      <EmptyState
        title="Unsupervised anomaly detectors have not been trained yet"
        description="Run `python scripts/train_anomaly.py` after Module 4 models are ready to inspect Isolation Forest, LOF, statistical baseline metrics, and supervised overlap."
      />
    );
  }

  const loading =
    summaryQuery.isLoading ||
    comparisonQuery.isLoading ||
    distributionsQuery.isLoading ||
    thresholdQuery.isLoading ||
    overlapQuery.isLoading ||
    evaluationQuery.isLoading;

  if (loading) {
    return <LoadingState label="Loading anomaly detector scores, overlap, and benchmarks..." />;
  }

  const firstError =
    summaryQuery.error ||
    comparisonQuery.error ||
    distributionsQuery.error ||
    thresholdQuery.error ||
    overlapQuery.error ||
    evaluationQuery.error;

  if (firstError) {
    return (
      <ErrorState
        title="Failed to load anomaly intelligence reports"
        message={firstError.message}
        onRetry={() => {
          void summaryQuery.refetch();
          void comparisonQuery.refetch();
          void distributionsQuery.refetch();
          void thresholdQuery.refetch();
          void overlapQuery.refetch();
          void evaluationQuery.refetch();
        }}
      />
    );
  }

  const summary = summaryQuery.data!;
  const comp = comparisonQuery.data!;
  const dist = distributionsQuery.data!;
  const thresh = thresholdQuery.data!;
  const overlap = overlapQuery.data!;
  const evalData = evaluationQuery.data!;
  const sel = summary.selected_detector;
  const testTotal = summary.split_sizes.test ?? 0;
  const testAlerts = sel.test_metrics.predicted_alerts;
  const testRatePct = testTotal > 0 ? (100 * testAlerts) / testTotal : 0;

  const prSeries = Object.entries(comp.validation_curves).map(
    ([name, sample]: [string, ModelCurveSample], idx) => ({
      name,
      color: COLORS[idx % COLORS.length],
      points: sample.pr_curve.map((p) => ({ x: p.recall, y: p.precision })),
    }),
  );

  const rocSeries = Object.entries(comp.validation_curves).map(
    ([name, sample]: [string, ModelCurveSample], idx) => ({
      name,
      color: COLORS[idx % COLORS.length],
      points: sample.roc_curve.map((p) => ({ x: p.fpr, y: p.tpr })),
    }),
  );

  const maxHistCount = Math.max(...dist.validation.histogram.map((b) => b.count), 1);

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 5 — Unsupervised Anomaly Intelligence
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-100">
              Selected Detector: {sel.display_name}
            </h2>
            <p className="mt-1 text-xs text-slate-400">{dist.score_disclaimer}</p>
          </div>
          <span className="rounded-full border border-blue-500/30 bg-blue-950/40 px-3 py-1 font-mono text-xs text-blue-300">
            {summary.profile} · {summary.dataset_version} · {summary.feature_version}
          </span>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Radar className="h-4 w-4 text-blue-400" />
            Evaluated Test Volume
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {testTotal.toLocaleString()} tx
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Flagged: {testAlerts.toLocaleString()} ({testRatePct.toFixed(3)}%)
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <SlidersHorizontal className="h-4 w-4 text-amber-400" />
            Frozen Score Cutoff
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {sel.selected_threshold} / 100
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Test PR-AUC: {sel.test_metrics.pr_auc.toFixed(4)} · ROC-AUC:{" "}
            {sel.test_metrics.roc_auc.toFixed(4)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <AlertTriangle className="h-4 w-4 text-rose-400" />
            Test Precision / Recall / FPR
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {(sel.test_metrics.precision * 100).toFixed(2)}% /{" "}
            {(sel.test_metrics.recall * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            FP: {sel.test_metrics.confusion_matrix.fp.toLocaleString()} · FPR:{" "}
            {(sel.test_metrics.fpr * 100).toFixed(3)}%
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Activity className="h-4 w-4 text-emerald-400" />
            Inference & Footprint
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {sel.inference_benchmark.latency_p95_ms.toFixed(2)} ms P95
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {sel.inference_benchmark.batch_throughput_tx_per_sec.toLocaleString()} tx/s ·{" "}
            {sel.artifact_size_mb} MB
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Layers className="h-4 w-4 text-blue-400" />
          Unsupervised Detector Comparison (Validation Selection — Train P99 Baseline)
        </h3>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Detector</th>
                <th className="py-2 pr-3 font-medium">Fit Rows</th>
                <th className="py-2 pr-3 font-medium">Val PR-AUC</th>
                <th className="py-2 pr-3 font-medium">Val ROC-AUC</th>
                <th className="py-2 pr-3 font-medium">Precision@P99</th>
                <th className="py-2 pr-3 font-medium">Recall@P99</th>
                <th className="py-2 pr-3 font-medium">Train (s)</th>
                <th className="py-2 font-medium">P95 (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {comp.detectors.map((row) => {
                const isWinner = row.detector_id === comp.selected_candidate_id;
                return (
                  <tr key={row.detector_id} className={isWinner ? "bg-blue-950/25" : undefined}>
                    <td className="py-2.5 pr-3 font-medium text-slate-200">
                      {row.display_name}
                      {isWinner && (
                        <span className="ml-2 rounded bg-blue-600/30 px-1.5 py-0.5 text-[10px] text-blue-300">
                          SELECTED
                        </span>
                      )}
                      {row.label_assisted_novelty && (
                        <span className="ml-2 rounded bg-amber-600/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                          LABEL-ASSISTED
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-300">
                      {row.train_rows_used.toLocaleString()}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-emerald-300">
                      {row.validation_metrics.pr_auc.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {row.validation_metrics.roc_auc.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {row.validation_metrics.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {row.validation_metrics.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-400">{row.training_duration_seconds}s</td>
                    <td className="py-2.5 text-slate-400">
                      {row.inference_benchmark.latency_p95_ms.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-3">
        <CurveCard
          title="Validation Precision-Recall Curves"
          xLabel="Recall"
          yLabel="Precision"
          series={prSeries}
        />
        <CurveCard
          title="Validation ROC Curves"
          xLabel="False Positive Rate"
          yLabel="True Positive Rate"
          series={rocSeries}
          diagonal
        />
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Validation Score Distribution (0–100 Index)
          </h4>
          <div className="mt-3 space-y-2 text-xs">
            {dist.validation.histogram.map((b) => (
              <div key={`${b.bin_start}-${b.bin_end}`} className="flex items-center gap-2">
                <span className="w-16 font-mono text-[11px] text-slate-400">
                  {b.bin_start}-{b.bin_end}
                </span>
                <div className="h-3 flex-1 overflow-hidden rounded bg-slate-800">
                  <div
                    className="h-full bg-blue-500"
                    style={{ width: `${Math.max((100 * b.count) / maxHistCount, 1)}%` }}
                  />
                </div>
                <span className="w-14 text-right font-mono text-[11px] text-slate-300">
                  {b.count.toLocaleString()}
                </span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[11px] text-slate-400">
            Median Score — Genuine: {dist.validation.genuine.median.toFixed(2)} vs Fraud:{" "}
            {dist.validation.fraud.median.toFixed(2)}
          </p>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <ThresholdAlertChart sweep={thresh.sweep} selectedThreshold={thresh.selected_threshold} />

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <GitCompare className="h-4 w-4 text-blue-400" />
            Supervised (M4) vs Unsupervised (M5) Overlap
          </h3>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            {[overlap.validation, overlap.test]
              .filter((x): x is NonNullable<typeof x> => x !== null)
              .map((ov) => (
                <div
                  key={ov.split}
                  className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs"
                >
                  <p className="font-semibold uppercase text-slate-200">{ov.split} Split</p>
                  <div className="mt-2 space-y-1 text-slate-300">
                    <p>Caught by Both: {ov.detected_by_both}</p>
                    <p>Supervised Only TP: {ov.detected_only_supervised}</p>
                    <p className="text-emerald-300">Anomaly Only TP: {ov.detected_only_anomaly}</p>
                    <p className="text-rose-300">Missed by Both: {ov.missed_by_both}</p>
                    <p className="text-amber-300">
                      Extra Genuine FPs: {ov.additional_genuine_fp_from_anomaly} (+
                      {ov.additional_alert_volume_pct}%)
                    </p>
                  </div>
                  <p className="mt-2 text-[11px] text-slate-400">{ov.assessment}</p>
                </div>
              ))}
          </div>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <FlaskConical className="h-4 w-4 text-blue-400" />
            Synthetic Novel Behavior Scenarios (is_synthetic=True)
          </h3>
          <div className="mt-4 space-y-3">
            {evalData.novel_behavior_experiments.scenarios.map((sc) => (
              <div
                key={sc.scenario}
                className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-slate-200">{sc.scenario}</span>
                  <span
                    className={
                      sc.flagged_at_selected_threshold
                        ? "rounded bg-rose-950/60 px-2 py-0.5 text-rose-300"
                        : "rounded bg-slate-800 px-2 py-0.5 text-slate-300"
                    }
                  >
                    Score {sc.normalized_anomaly_score.toFixed(1)}/100
                  </span>
                </div>
                <ul className="mt-2 list-disc space-y-0.5 pl-4 text-[11px] text-slate-400">
                  {sc.behavioral_indicators.map((ind) => (
                    <li key={ind}>{ind}</li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            Anomaly Rate by Type (Held-Out Test) & Limitations
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Total</th>
                  <th className="py-2 pr-3 font-medium">Flagged</th>
                  <th className="py-2 pr-3 font-medium">Rate %</th>
                  <th className="py-2 font-medium">Fraud Caught</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evalData.test_breakdown.by_transaction_type.map((row) => (
                  <tr key={row.type}>
                    <td className="py-2 pr-3 font-mono text-slate-200">{row.type}</td>
                    <td className="py-2 pr-3 text-slate-300">{row.total.toLocaleString()}</td>
                    <td className="py-2 pr-3 text-amber-300">{row.flagged_anomalies}</td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {row.anomaly_rate_pct.toFixed(2)}%
                    </td>
                    <td className="py-2 text-emerald-300">{row.flagged_fraud}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="mt-4 list-disc space-y-1.5 pl-4 text-xs text-slate-400">
            {summary.limitations.map((lim) => (
              <li key={lim}>{lim}</li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
}
