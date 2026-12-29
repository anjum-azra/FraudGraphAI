import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Award,
  CheckCircle2,
  Gauge,
  Layers,
  Scale,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import { apiClient } from "../api/client";
import { EmptyState, ErrorState, LoadingState } from "../components/StatusStates";
import type { ModelCurveSample, ThresholdSweepPoint } from "../types/api";

const CURVE_COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6"];

function buildPolylinePoints(
  pts: Array<{ x: number; y: number }>,
  width: number,
  height: number,
  pad: number,
): string {
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  return pts
    .map((p) => {
      const cx = pad + Math.min(Math.max(p.x, 0), 1) * innerW;
      const cy = height - pad - Math.min(Math.max(p.y, 0), 1) * innerH;
      return `${cx.toFixed(1)},${cy.toFixed(1)}`;
    })
    .join(" ");
}

function CurvePlot({
  title,
  xLabel,
  yLabel,
  series,
  showDiagonal,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  series: Array<{ name: string; color: string; points: Array<{ x: number; y: number }> }>;
  showDiagonal?: boolean;
}) {
  const W = 340;
  const H = 200;
  const P = 28;
  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">{title}</h4>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full overflow-visible">
        <rect
          x={P}
          y={P}
          width={W - P * 2}
          height={H - P * 2}
          fill="#0b1220"
          stroke="#1e293b"
          strokeWidth={1}
        />
        {showDiagonal && (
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
              points={buildPolylinePoints(s.points, W, H, P)}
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

function ThresholdCurveChart({
  sweep,
  selectedThreshold,
}: {
  sweep: ThresholdSweepPoint[];
  selectedThreshold: number;
}) {
  const W = 520;
  const H = 200;
  const P = 28;
  const innerW = W - P * 2;
  const selX = P + Math.min(Math.max(selectedThreshold, 0), 1) * innerW;

  const precisionPts = sweep.map((s) => ({ x: s.threshold, y: s.precision }));
  const recallPts = sweep.map((s) => ({ x: s.threshold, y: s.recall }));
  const f1Pts = sweep.map((s) => ({ x: s.threshold, y: s.f1_score }));

  return (
    <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
        Validation Threshold Sweep (Precision / Recall / F1)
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
          points={buildPolylinePoints(precisionPts, W, H, P)}
        />
        <polyline
          fill="none"
          stroke="#f43f5e"
          strokeWidth={2}
          points={buildPolylinePoints(recallPts, W, H, P)}
        />
        <polyline
          fill="none"
          stroke="#10b981"
          strokeWidth={2}
          points={buildPolylinePoints(f1Pts, W, H, P)}
        />
        <line x1={selX} y1={P} x2={selX} y2={H - P} stroke="#eab308" strokeDasharray="4 4" />
        <text x={W / 2} y={H - 4} textAnchor="middle" fill="#94a3b8" fontSize={10}>
          Decision Threshold (Selected: {selectedThreshold})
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
          <span className="h-2 w-2 rounded-full bg-emerald-500" /> F1-Score
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-amber-400" /> Frozen Threshold
        </span>
      </div>
    </div>
  );
}

export function ModelIntelligencePage() {
  const statusQuery = useQuery({
    queryKey: ["model-status"],
    queryFn: ({ signal }) => apiClient.getModelStatus(signal),
  });

  const isTrained = Boolean(statusQuery.data?.trained);

  const comparisonQuery = useQuery({
    queryKey: ["model-comparison"],
    queryFn: ({ signal }) => apiClient.getModelComparison(signal),
    enabled: isTrained,
  });
  const evaluationQuery = useQuery({
    queryKey: ["model-evaluation"],
    queryFn: ({ signal }) => apiClient.getModelEvaluation(signal),
    enabled: isTrained,
  });
  const thresholdQuery = useQuery({
    queryKey: ["model-threshold"],
    queryFn: ({ signal }) => apiClient.getModelThresholdAnalysis(signal),
    enabled: isTrained,
  });
  const ablationQuery = useQuery({
    queryKey: ["model-ablation"],
    queryFn: ({ signal }) => apiClient.getModelAblation(signal),
    enabled: isTrained,
  });
  const benchmarksQuery = useQuery({
    queryKey: ["model-benchmarks"],
    queryFn: ({ signal }) => apiClient.getModelBenchmarks(signal),
    enabled: isTrained,
  });

  if (statusQuery.isLoading) {
    return <LoadingState label="Checking Module 4 supervised model artifacts..." />;
  }

  if (statusQuery.isError) {
    return (
      <ErrorState
        title="Unable to check model training status"
        message={statusQuery.error.message}
        onRetry={() => void statusQuery.refetch()}
      />
    );
  }

  const statusData = statusQuery.data;
  if (!statusData) return null;

  if (!statusData.trained) {
    return (
      <EmptyState
        title="Supervised ML models have not been trained yet"
        description="Run `python scripts/train_models.py` after Module 3 features are ready to view model comparisons, PR/ROC curves, ablations, calibration, and held-out test metrics."
      />
    );
  }

  const loading =
    comparisonQuery.isLoading ||
    evaluationQuery.isLoading ||
    thresholdQuery.isLoading ||
    ablationQuery.isLoading ||
    benchmarksQuery.isLoading;

  if (loading) {
    return <LoadingState label="Loading trained model metrics, curves, and benchmarks..." />;
  }

  const firstError =
    comparisonQuery.error ||
    evaluationQuery.error ||
    thresholdQuery.error ||
    ablationQuery.error ||
    benchmarksQuery.error;

  if (firstError) {
    return (
      <ErrorState
        title="Failed to load model intelligence reports"
        message={firstError.message}
        onRetry={() => {
          void comparisonQuery.refetch();
          void evaluationQuery.refetch();
          void thresholdQuery.refetch();
          void ablationQuery.refetch();
          void benchmarksQuery.refetch();
        }}
      />
    );
  }

  const comp = comparisonQuery.data!;
  const evalReport = evaluationQuery.data!;
  const thresh = thresholdQuery.data!;
  const ablation = ablationQuery.data!;
  const bench = benchmarksQuery.data!;
  const sel = comp.selected_model;

  const prSeries = Object.entries(comp.validation_curves).map(
    ([name, sample]: [string, ModelCurveSample], idx) => ({
      name,
      color: CURVE_COLORS[idx % CURVE_COLORS.length],
      points: sample.pr_curve.map((pt) => ({ x: pt.recall, y: pt.precision })),
    }),
  );

  const rocSeries = Object.entries(comp.validation_curves).map(
    ([name, sample]: [string, ModelCurveSample], idx) => ({
      name,
      color: CURVE_COLORS[idx % CURVE_COLORS.length],
      points: sample.roc_curve.map((pt) => ({ x: pt.fpr, y: pt.tpr })),
    }),
  );

  const calSeries = Object.entries(evalReport.calibration.methods).map(([name, m], idx) => ({
    name: `${name} (Brier ${m.brier_score.toFixed(5)})`,
    color: CURVE_COLORS[idx % CURVE_COLORS.length],
    points: m.reliability_bins.map((b) => ({ x: b.mean_predicted, y: b.fraction_positive })),
  }));

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-blue-400">
              Module 4 — Model Intelligence & Evaluation
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-100">
              Selected Model: {sel.display_name}
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Risk probabilities indicate investigative triage priority only, never confirmed proof
              of fraud. Trained strictly on chronological simulated PaySim splits.
            </p>
          </div>
          <span className="rounded-full border border-blue-500/30 bg-blue-950/40 px-3 py-1 font-mono text-xs text-blue-300">
            {bench.profile} · {comp.dataset_version} · {comp.feature_version}
          </span>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Award className="h-4 w-4 text-blue-400" />
            Held-Out Test PR-AUC
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {sel.test_metrics.pr_auc.toFixed(4)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Val PR-AUC: {sel.validation_metrics.pr_auc.toFixed(4)} · ROC-AUC:{" "}
            {sel.test_metrics.roc_auc.toFixed(4)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            Test Precision / Recall / F1
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {(sel.test_metrics.precision * 100).toFixed(1)}% /{" "}
            {(sel.test_metrics.recall * 100).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            F1: {sel.test_metrics.f1_score.toFixed(4)} · FPR:{" "}
            {(sel.test_metrics.fpr * 100).toFixed(3)}%
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <SlidersHorizontal className="h-4 w-4 text-amber-400" />
            Frozen Decision Threshold
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">{sel.selected_threshold}</p>
          <p className="mt-1 text-xs text-slate-500">
            Calibration: {sel.calibration_method} · Cost(FP {thresh.cost_fp} / FN {thresh.cost_fn})
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Gauge className="h-4 w-4 text-blue-400" />
            Inference Latency & Footprint
          </div>
          <p className="mt-2 text-xl font-semibold text-slate-100">
            {sel.inference_benchmark.latency_p95_ms.toFixed(2)} ms P95
          </p>
          <p className="mt-1 text-xs text-slate-500">
            P50: {sel.inference_benchmark.latency_p50_ms.toFixed(2)} ms ·{" "}
            {sel.inference_benchmark.batch_throughput_tx_per_sec.toLocaleString()} tx/s ·{" "}
            {sel.artifact_size_mb} MB
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-navy-900 p-5">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Scale className="h-4 w-4 text-blue-400" />
          Candidate Model Comparison (Validation Selection — Criterion: PR-AUC)
        </h3>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="py-2 pr-3 font-medium">Imbalance</th>
                <th className="py-2 pr-3 font-medium">PR-AUC</th>
                <th className="py-2 pr-3 font-medium">ROC-AUC</th>
                <th className="py-2 pr-3 font-medium">Precision</th>
                <th className="py-2 pr-3 font-medium">Recall</th>
                <th className="py-2 pr-3 font-medium">F1</th>
                <th className="py-2 pr-3 font-medium">Train (s)</th>
                <th className="py-2 font-medium">P95 (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {comp.models.map((row) => {
                const isWinner = row.model_id === comp.selected_candidate_id;
                return (
                  <tr key={row.model_id} className={isWinner ? "bg-blue-950/25" : undefined}>
                    <td className="py-2.5 pr-3 font-medium text-slate-200">
                      {row.display_name}
                      {isWinner && (
                        <span className="ml-2 rounded bg-blue-600/30 px-1.5 py-0.5 text-[10px] text-blue-300">
                          SELECTED
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-400">
                      {row.imbalance_strategy}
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
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {row.validation_metrics.f1_score.toFixed(4)}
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
        <CurvePlot
          title="Precision-Recall Curves (Validation)"
          xLabel="Recall"
          yLabel="Precision"
          series={prSeries}
        />
        <CurvePlot
          title="ROC Curves (Validation)"
          xLabel="False Positive Rate"
          yLabel="True Positive Rate"
          series={rocSeries}
          showDiagonal
        />
        <CurvePlot
          title={`Calibration Reliability (Best: ${evalReport.calibration.best_method})`}
          xLabel="Mean Predicted Probability"
          yLabel="Observed Fraction Positive"
          series={calSeries}
          showDiagonal
        />
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <ThresholdCurveChart sweep={thresh.sweep} selectedThreshold={thresh.selected_threshold} />

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-4">
          <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <Activity className="h-4 w-4 text-blue-400" />
            Confusion Matrices (Frozen Threshold: {sel.selected_threshold})
          </h4>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            {[
              { title: "Validation Split", cm: sel.validation_metrics.confusion_matrix },
              { title: "Held-Out Test Split", cm: sel.test_metrics.confusion_matrix },
            ].map((panel) => (
              <div
                key={panel.title}
                className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs"
              >
                <p className="font-semibold text-slate-200">{panel.title}</p>
                <div className="mt-2 grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded bg-slate-900 p-2">
                    <span className="text-[10px] text-slate-400">TN (Genuine OK)</span>
                    <p className="text-sm font-semibold text-slate-200">
                      {panel.cm.tn.toLocaleString()}
                    </p>
                  </div>
                  <div className="rounded bg-amber-950/30 p-2">
                    <span className="text-[10px] text-amber-300">FP (False Alert)</span>
                    <p className="text-sm font-semibold text-amber-200">
                      {panel.cm.fp.toLocaleString()}
                    </p>
                  </div>
                  <div className="rounded bg-rose-950/30 p-2">
                    <span className="text-[10px] text-rose-300">FN (Missed Fraud)</span>
                    <p className="text-sm font-semibold text-rose-200">
                      {panel.cm.fn.toLocaleString()}
                    </p>
                  </div>
                  <div className="rounded bg-emerald-950/30 p-2">
                    <span className="text-[10px] text-emerald-300">TP (Caught Fraud)</span>
                    <p className="text-sm font-semibold text-emerald-200">
                      {panel.cm.tp.toLocaleString()}
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Layers className="h-4 w-4 text-blue-400" />
            Feature-Group & Shortcut Ablation ({ablation.base_model})
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Group</th>
                  <th className="py-2 pr-3 font-medium">Features</th>
                  <th className="py-2 pr-3 font-medium">Val PR-AUC</th>
                  <th className="py-2 pr-3 font-medium">Val ROC-AUC</th>
                  <th className="py-2 font-medium">Val F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {ablation.groups.map((g) => (
                  <tr key={g.group_name}>
                    <td className="py-2.5 pr-3 font-mono text-slate-200">{g.group_name}</td>
                    <td className="py-2.5 pr-3 text-slate-300">{g.feature_count}</td>
                    <td className="py-2.5 pr-3 font-mono text-emerald-300">
                      {g.validation_pr_auc.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {g.validation_roc_auc.toFixed(4)}
                    </td>
                    <td className="py-2.5 font-mono text-slate-300">
                      {g.validation_f1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-navy-900 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            Held-Out Test Error Breakdown & Model Limitations
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Tx Type</th>
                  <th className="py-2 pr-3 font-medium">Count</th>
                  <th className="py-2 pr-3 font-medium">TP</th>
                  <th className="py-2 pr-3 font-medium">FP</th>
                  <th className="py-2 font-medium">FN</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evalReport.error_analysis.test.by_transaction_type.map((row) => (
                  <tr key={row.type}>
                    <td className="py-2 pr-3 font-mono text-slate-200">{row.type}</td>
                    <td className="py-2 pr-3 text-slate-300">{row.total.toLocaleString()}</td>
                    <td className="py-2 pr-3 text-emerald-300">{row.tp}</td>
                    <td className="py-2 pr-3 text-amber-300">{row.fp}</td>
                    <td className="py-2 text-rose-300">{row.fn}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="mt-4 list-disc space-y-1.5 pl-4 text-xs text-slate-400">
            {evalReport.error_analysis.test.limitations.map((lim) => (
              <li key={lim}>{lim}</li>
            ))}
            <li>{evalReport.calibration.note}</li>
          </ul>
        </div>
      </section>
    </div>
  );
}
