"""Read-only dataset analytics service loading generated Module 2 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.datasets import (
    DatasetQualityResponse,
    DatasetSplitsResponse,
    DatasetStatusResponse,
    DatasetSummaryResponse,
    GraphExplorationSummary,
    SplitPartitionInfo,
    TemporalAnalysisResponse,
    TemporalStepPoint,
    TransactionTypesResponse,
    TransactionTypeStat,
)


class DatasetAnalyticsService:
    """Serves generated dataset quality, EDA, split, and graph artifacts safely."""

    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.dataset_artifacts_root)
        self.config_path = self.root / settings.dataset_config_path
        self._cfg = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {
                "dataset": {
                    "name": "paysim",
                    "display_name": "PaySim Synthetic Mobile Money Transactions",
                    "source_url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
                    "expected_filename": "PS_20174392719_1491204439457_log.csv",
                    "is_synthetic": True,
                    "disclosure": (
                        "PaySim contains simulated mobile money transactions, "
                        "not actual private banking records."
                    ),
                },
                "paths": {
                    "raw_dir": "data/raw",
                    "metadata_dir": "data/metadata",
                    "data_quality_dir": "reports/data_quality",
                    "eda_dir": "reports/eda",
                },
            }
        with self.config_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        return dict(loaded) if isinstance(loaded, dict) else {}

    def _path(self, key: str, filename: str) -> Path:
        return self.root / str(self._cfg["paths"][key]) / filename

    def _read_json(self, path: Path, artifact_name: str) -> dict[str, Any]:
        if not path.exists():
            raise ResourceNotFoundError(
                f"Dataset artifact '{artifact_name}' is not available yet. "
                "Run scripts/run_module2_pipeline.py after placing the PaySim CSV.",
                error_code="DATASET_ARTIFACT_NOT_FOUND",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data)

    def get_status(self) -> DatasetStatusResponse:
        """Return dataset processing status and artifact presence."""
        ds = self._cfg["dataset"]
        raw_csv = self._path("raw_dir", str(ds["expected_filename"]))
        meta_path = self._path("metadata_dir", "dataset_metadata.json")
        quality_path = self._path("data_quality_dir", "quality_report.json")
        eda_path = self._path("eda_dir", "eda_summary.json")
        splits_path = self._path("metadata_dir", "split_manifest.json")
        graph_path = self._path("eda_dir", "graph_exploration.json")

        artifacts = {
            "dataset_metadata": meta_path.exists(),
            "quality_report": quality_path.exists(),
            "eda_summary": eda_path.exists(),
            "split_manifest": splits_path.exists(),
            "graph_exploration": graph_path.exists(),
        }

        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        return DatasetStatusResponse(
            dataset_name=str(ds["name"]),
            display_name=str(ds["display_name"]),
            source_url=str(ds["source_url"]),
            is_synthetic=bool(ds.get("is_synthetic", True)),
            disclosure=str(ds["disclosure"]),
            raw_dataset_present=raw_csv.exists(),
            processed=all(artifacts.values()),
            profile=meta.get("profile"),
            source_sha256=meta.get("source_sha256"),
            retained_rows=meta.get("retained_rows"),
            raw_rows_scanned=meta.get("raw_rows_scanned"),
            sampling_method=meta.get("sampling_method"),
            ingested_at_utc=meta.get("ingested_at_utc"),
            available_artifacts=artifacts,
        )

    def get_summary(self) -> DatasetSummaryResponse:
        """Return overview, class imbalance, amount, balance, and aggregate graph metrics."""
        eda = self._read_json(self._path("eda_dir", "eda_summary.json"), "eda_summary")
        raw_graph = eda.get("graph_exploration")
        graph_summary = None
        if isinstance(raw_graph, dict):
            graph_summary = GraphExplorationSummary(
                unique_nodes=int(raw_graph["unique_nodes"]),
                transaction_edges=int(raw_graph["transaction_edges"]),
                unique_account_relationships=int(raw_graph["unique_account_relationships"]),
                repeated_relationship_edges=int(raw_graph["repeated_relationship_edges"]),
                in_degree_distribution=raw_graph["in_degree_distribution"],
                out_degree_distribution=raw_graph["out_degree_distribution"],
                weakly_connected_components_count=int(
                    raw_graph["weakly_connected_components_count"]
                ),
                largest_wcc_size=int(raw_graph["largest_wcc_size"]),
                sampling=raw_graph["sampling"],
                interpretation_note=str(raw_graph["interpretation_note"]),
            )

        return DatasetSummaryResponse(
            overview=eda["overview"],
            class_imbalance=eda["class_imbalance"],
            amount_analysis=eda["amount_analysis"],
            balance_analysis=eda["balance_analysis"],
            graph_exploration=graph_summary,
        )

    def get_quality(self) -> DatasetQualityResponse:
        """Return validated data quality report."""
        quality = self._read_json(
            self._path("data_quality_dir", "quality_report.json"), "quality_report"
        )
        return DatasetQualityResponse(**quality)

    def get_transaction_types(self) -> TransactionTypesResponse:
        """Return per-type volume, amount, and fraud-rate metrics."""
        eda = self._read_json(self._path("eda_dir", "eda_summary.json"), "eda_summary")
        items = [TransactionTypeStat(**row) for row in eda["transaction_types"]]
        return TransactionTypesResponse(
            dataset_label=str(eda["overview"]["dataset_label"]),
            items=items,
        )

    def get_temporal_analysis(self) -> TemporalAnalysisResponse:
        """Return simulated time-step volume and fraud-rate series."""
        eda = self._read_json(self._path("eda_dir", "eda_summary.json"), "eda_summary")
        t = eda["temporal_analysis"]
        return TemporalAnalysisResponse(
            dataset_label=str(eda["overview"]["dataset_label"]),
            note=str(t["note"]),
            step_count=int(t["step_count"]),
            peak_volume_step=(
                TemporalStepPoint(**t["peak_volume_step"]) if t.get("peak_volume_step") else None
            ),
            peak_fraud_step=(
                TemporalStepPoint(**t["peak_fraud_step"]) if t.get("peak_fraud_step") else None
            ),
            unusual_volume_spike_steps=[int(s) for s in t.get("unusual_volume_spike_steps", [])],
            series=[TemporalStepPoint(**pt) for pt in t.get("series", [])],
        )

    def get_splits(self) -> DatasetSplitsResponse:
        """Return chronological train/validation/test split manifest."""
        splits = self._read_json(
            self._path("metadata_dir", "split_manifest.json"), "split_manifest"
        )
        partitions = {
            name: SplitPartitionInfo(**{k: v for k, v in p.items() if k != "output_path"})
            for name, p in splits["partitions"].items()
        }
        return DatasetSplitsResponse(
            dataset_version=str(splits["dataset_version"]),
            source_sha256=str(splits["source_sha256"]),
            created_at_utc=str(splits["created_at_utc"]),
            split_config=splits["split_config"],
            time_boundaries=splits["time_boundaries"],
            partitions=partitions,
            warnings=list(splits.get("warnings", [])),
        )
