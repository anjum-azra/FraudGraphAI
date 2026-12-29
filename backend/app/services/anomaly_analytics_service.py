"""Read-only service loading generated Module 5 anomaly detection artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.anomaly import (
    AnomalyComparisonResponse,
    AnomalyDistributionsResponse,
    AnomalyEvaluationResponse,
    AnomalyStatusResponse,
    AnomalySummaryResponse,
    AnomalyThresholdAnalysisResponse,
    AnomalyVersionsResponse,
    SupervisedVsUnsupervisedResponse,
)


class AnomalyAnalyticsService:
    """Serves generated anomaly detector registry, scores, thresholds, and overlap reports."""

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.dataset_artifacts_root)
        self.anomaly_dir = self.root / "artifacts" / "anomaly"
        self.reports_dir = self.root / "reports" / "anomaly"

    def _read_json(self, path: Path, name: str) -> dict[str, Any]:
        if not path.exists():
            raise ResourceNotFoundError(
                f"Anomaly artifact '{name}' is not available yet. "
                "Run scripts/train_anomaly.py first.",
                error_code="ANOMALY_ARTIFACT_NOT_FOUND",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data)

    def get_status(self) -> AnomalyStatusResponse:
        """Return Module 5 anomaly artifact availability status."""
        registry_path = self.anomaly_dir / "registry.json"
        selected_path = self.anomaly_dir / "selected_anomaly_v1" / "detector.joblib"
        comparison_path = self.reports_dir / "detector_comparison.json"
        dist_path = self.reports_dir / "score_distributions.json"
        thresh_path = self.reports_dir / "threshold_analysis.json"
        overlap_path = self.reports_dir / "supervised_vs_unsupervised.json"
        eval_path = self.reports_dir / "anomaly_evaluation.json"

        artifacts = {
            "registry": registry_path.exists(),
            "selected_detector_artifact": selected_path.exists(),
            "detector_comparison": comparison_path.exists(),
            "score_distributions": dist_path.exists(),
            "threshold_analysis": thresh_path.exists(),
            "supervised_vs_unsupervised": overlap_path.exists(),
            "anomaly_evaluation": eval_path.exists(),
        }

        registry: dict[str, Any] = {}
        if registry_path.exists():
            registry = json.loads(registry_path.read_text(encoding="utf-8"))

        return AnomalyStatusResponse(
            profile=registry.get("profile"),
            trained=all(artifacts.values()),
            selected_detector_id=registry.get("selected_detector_id"),
            selected_candidate_id=registry.get("selected_candidate_id"),
            dataset_version=registry.get("dataset_version"),
            feature_version=registry.get("feature_version"),
            updated_at_utc=registry.get("updated_at_utc"),
            available_artifacts=artifacts,
        )

    def get_versions(self) -> AnomalyVersionsResponse:
        """Return registered detector versions and frozen selected detector."""
        reg = self._read_json(self.anomaly_dir / "registry.json", "registry")
        return AnomalyVersionsResponse(**reg)

    def get_summary(self) -> AnomalySummaryResponse:
        """Return selected detector headline metrics and limitations."""
        reg = self._read_json(self.anomaly_dir / "registry.json", "registry")
        ev = self._read_json(self.reports_dir / "anomaly_evaluation.json", "anomaly_evaluation")
        return AnomalySummaryResponse(
            profile=str(reg["profile"]),
            dataset_version=str(reg["dataset_version"]),
            feature_version=str(reg["feature_version"]),
            selected_detector_id=str(reg["selected_detector_id"]),
            selected_candidate_id=str(reg["selected_candidate_id"]),
            selected_detector=dict(reg["selected_detector"]),
            split_sizes=dict(ev["split_sizes"]),
            total_pipeline_duration_seconds=float(ev["total_pipeline_duration_seconds"]),
            peak_traced_memory_mb=float(ev["peak_traced_memory_mb"]),
            limitations=list(ev["limitations"]),
        )

    def get_comparison(self) -> AnomalyComparisonResponse:
        """Return detector comparison table, PR/ROC curves, and feature-group results."""
        comp = self._read_json(self.reports_dir / "detector_comparison.json", "detector_comparison")
        return AnomalyComparisonResponse(**comp)

    def get_distributions(self) -> AnomalyDistributionsResponse:
        """Return normalized anomaly score distributions on Validation and Test."""
        dist = self._read_json(self.reports_dir / "score_distributions.json", "score_distributions")
        return AnomalyDistributionsResponse(**dist)

    def get_threshold_analysis(self) -> AnomalyThresholdAnalysisResponse:
        """Return percentile, budget, and cost-sweep threshold analysis."""
        thresh = self._read_json(self.reports_dir / "threshold_analysis.json", "threshold_analysis")
        return AnomalyThresholdAnalysisResponse(**thresh)

    def get_supervised_comparison(self) -> SupervisedVsUnsupervisedResponse:
        """Return supervised (M4) vs unsupervised (M5) detection overlap report."""
        ov = self._read_json(
            self.reports_dir / "supervised_vs_unsupervised.json",
            "supervised_vs_unsupervised",
        )
        return SupervisedVsUnsupervisedResponse(**ov)

    def get_evaluation(self) -> AnomalyEvaluationResponse:
        """Return transaction-type/temporal anomaly breakdown, novel scenarios, and benchmarks."""
        ev = self._read_json(self.reports_dir / "anomaly_evaluation.json", "anomaly_evaluation")
        return AnomalyEvaluationResponse(**ev)
