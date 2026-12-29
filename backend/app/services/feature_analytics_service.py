"""Read-only service loading generated Module 3 feature artifacts safely."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.features import (
    FeatureBenchmarksResponse,
    FeatureGroupsResponse,
    FeatureQualityResponse,
    FeatureRegistryResponse,
    FeatureStatusResponse,
    FeatureSummaryResponse,
)


class FeatureAnalyticsService:
    """Serves generated feature registry, quality, groups, and benchmark artifacts."""

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.dataset_artifacts_root)
        self.features_dir = self.root / "data" / "processed" / "features" / "v1"
        self.reports_dir = self.root / "reports" / "features"

    def _read_json(self, path: Path, name: str) -> dict[str, Any]:
        if not path.exists():
            raise ResourceNotFoundError(
                f"Feature artifact '{name}' is not available yet. "
                "Run scripts/generate_features.py first.",
                error_code="FEATURE_ARTIFACT_NOT_FOUND",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data)

    def get_status(self) -> FeatureStatusResponse:
        """Return feature engineering artifact status."""
        manifest_path = self.features_dir / "feature_manifest.json"
        registry_path = self.features_dir / "feature_registry.json"
        quality_path = self.reports_dir / "feature_quality.json"
        bench_path = self.reports_dir / "feature_benchmarks.json"

        artifacts = {
            "feature_manifest": manifest_path.exists(),
            "feature_registry": registry_path.exists(),
            "feature_quality": quality_path.exists(),
            "feature_benchmarks": bench_path.exists(),
            "train_parquet": (self.features_dir / "train.parquet").exists(),
            "validation_parquet": (self.features_dir / "validation.parquet").exists(),
            "test_parquet": (self.features_dir / "test.parquet").exists(),
        }

        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        return FeatureStatusResponse(
            feature_version=str(manifest.get("feature_version", "v1")),
            generated=all(artifacts.values()),
            profile=manifest.get("profile"),
            feature_count=manifest.get("feature_count"),
            row_counts=manifest.get("row_counts"),
            dataset_version=manifest.get("dataset_version"),
            original_dataset_sha256=manifest.get("original_dataset_sha256"),
            generated_at_utc=manifest.get("generated_at_utc"),
            available_artifacts=artifacts,
        )

    def get_summary(self) -> FeatureSummaryResponse:
        """Return feature counts, row counts, and category breakdown."""
        manifest = self._read_json(self.features_dir / "feature_manifest.json", "feature_manifest")
        registry = self._read_json(self.features_dir / "feature_registry.json", "feature_registry")
        cat_counts = Counter(str(f["category"]) for f in registry["features"])
        return FeatureSummaryResponse(
            feature_version=str(manifest["feature_version"]),
            feature_count=int(manifest["feature_count"]),
            row_counts={str(k): int(v) for k, v in manifest["row_counts"].items()},
            category_counts=dict(cat_counts),
            preprocessing_version=str(manifest["preprocessing_version"]),
            profile=str(manifest["profile"]),
        )

    def get_registry(self) -> FeatureRegistryResponse:
        """Return full versioned feature dictionary."""
        registry = self._read_json(self.features_dir / "feature_registry.json", "feature_registry")
        return FeatureRegistryResponse(
            version=str(registry["version"]),
            feature_count=int(registry["feature_count"]),
            features=list(registry["features"]),
        )

    def get_groups(self) -> FeatureGroupsResponse:
        """Return ablation feature groups (A–E and simulator-robustness ablations)."""
        registry = self._read_json(self.features_dir / "feature_registry.json", "feature_registry")
        return FeatureGroupsResponse(
            version=str(registry["version"]),
            groups=dict(registry["groups"]),
        )

    def get_quality(self) -> FeatureQualityResponse:
        """Return training-data feature quality report."""
        quality = self._read_json(self.reports_dir / "feature_quality.json", "feature_quality")
        return FeatureQualityResponse(**quality)

    def get_benchmarks(self) -> FeatureBenchmarksResponse:
        """Return measured feature-generation performance benchmarks."""
        bench = self._read_json(self.reports_dir / "feature_benchmarks.json", "feature_benchmarks")
        return FeatureBenchmarksResponse(**bench)
