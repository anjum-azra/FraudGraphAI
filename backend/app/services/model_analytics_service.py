"""Read-only service loading generated Module 4 ML artifacts and reports safely."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.models import (
    AblationResponse,
    ModelBenchmarksResponse,
    ModelComparisonResponse,
    ModelEvaluationResponse,
    ModelMetricsResponse,
    ModelStatusResponse,
    ModelVersionsResponse,
    ThresholdAnalysisResponse,
)


class ModelAnalyticsService:
    """Serves generated model registry, metrics, ablations, calibration, and benchmarks."""

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.dataset_artifacts_root)
        self.models_dir = self.root / "artifacts" / "models"
        self.reports_dir = self.root / "reports" / "models"

    def _read_json(self, path: Path, name: str) -> dict[str, Any]:
        if not path.exists():
            raise ResourceNotFoundError(
                f"Model artifact '{name}' is not available yet. "
                "Run scripts/train_models.py first.",
                error_code="MODEL_ARTIFACT_NOT_FOUND",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data)

    def get_status(self) -> ModelStatusResponse:
        """Return Module 4 training status and artifact presence flags."""
        registry_path = self.models_dir / "registry.json"
        selected_model_path = self.models_dir / "selected_model_v1" / "model.joblib"
        comparison_path = self.reports_dir / "model_comparison.json"
        ablation_path = self.reports_dir / "ablation_results.json"
        threshold_path = self.reports_dir / "threshold_analysis.json"
        calibration_path = self.reports_dir / "calibration_report.json"
        error_path = self.reports_dir / "error_analysis.json"
        bench_path = self.reports_dir / "inference_benchmarks.json"

        artifacts = {
            "registry": registry_path.exists(),
            "selected_model_artifact": selected_model_path.exists(),
            "model_comparison": comparison_path.exists(),
            "ablation_results": ablation_path.exists(),
            "threshold_analysis": threshold_path.exists(),
            "calibration_report": calibration_path.exists(),
            "error_analysis": error_path.exists(),
            "inference_benchmarks": bench_path.exists(),
        }

        registry: dict[str, Any] = {}
        if registry_path.exists():
            registry = json.loads(registry_path.read_text(encoding="utf-8"))

        return ModelStatusResponse(
            profile=registry.get("profile"),
            trained=all(artifacts.values()),
            selected_model_id=registry.get("selected_model_id"),
            selected_candidate_id=registry.get("selected_candidate_id"),
            dataset_version=registry.get("dataset_version"),
            feature_version=registry.get("feature_version"),
            updated_at_utc=registry.get("updated_at_utc"),
            available_artifacts=artifacts,
        )

    def get_versions(self) -> ModelVersionsResponse:
        """Return registered candidate versions and selected frozen model metadata."""
        reg = self._read_json(self.models_dir / "registry.json", "registry")
        return ModelVersionsResponse(
            profile=str(reg["profile"]),
            dataset_version=str(reg["dataset_version"]),
            feature_version=str(reg["feature_version"]),
            updated_at_utc=str(reg["updated_at_utc"]),
            selected_model_id=str(reg["selected_model_id"]),
            selected_candidate_id=str(reg["selected_candidate_id"]),
            selected_model=dict(reg["selected_model"]),
            models=list(reg["models"]),
        )

    def get_metrics(self) -> ModelMetricsResponse:
        """Return frozen selected model validation/test metrics and candidate summaries."""
        reg = self._read_json(self.models_dir / "registry.json", "registry")
        return ModelMetricsResponse(
            profile=str(reg["profile"]),
            dataset_version=str(reg["dataset_version"]),
            feature_version=str(reg["feature_version"]),
            selected_model_id=str(reg["selected_model_id"]),
            selected_candidate_id=str(reg["selected_candidate_id"]),
            selected_model=dict(reg["selected_model"]),
            candidate_models=list(reg["models"]),
        )

    def get_comparison(self) -> ModelComparisonResponse:
        """Return full model comparison table plus validation and test PR/ROC curves."""
        comp = self._read_json(self.reports_dir / "model_comparison.json", "model_comparison")
        return ModelComparisonResponse(**comp)

    def get_evaluation(self) -> ModelEvaluationResponse:
        """Return calibration reliability report and validation/test error breakdowns."""
        reg = self._read_json(self.models_dir / "registry.json", "registry")
        cal = self._read_json(self.reports_dir / "calibration_report.json", "calibration_report")
        err = self._read_json(self.reports_dir / "error_analysis.json", "error_analysis")
        return ModelEvaluationResponse(
            selected_model_id=str(reg["selected_model_id"]),
            selected_candidate_id=str(reg["selected_candidate_id"]),
            calibration=cal,
            error_analysis=err,
        )

    def get_threshold_analysis(self) -> ThresholdAnalysisResponse:
        """Return validation threshold sweep and cost-based selected threshold."""
        thresh = self._read_json(self.reports_dir / "threshold_analysis.json", "threshold_analysis")
        return ThresholdAnalysisResponse(**thresh)

    def get_ablation(self) -> AblationResponse:
        """Return controlled feature-group and shortcut-robustness ablation metrics."""
        abl = self._read_json(self.reports_dir / "ablation_results.json", "ablation_results")
        return AblationResponse(**abl)

    def get_benchmarks(self) -> ModelBenchmarksResponse:
        """Return measured training duration, artifact footprint, and inference latency."""
        bench = self._read_json(
            self.reports_dir / "inference_benchmarks.json", "inference_benchmarks"
        )
        return ModelBenchmarksResponse(**bench)
