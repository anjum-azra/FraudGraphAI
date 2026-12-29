"""Chunk-based, memory-efficient PaySim CSV ingestion with profile support and metadata."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml.data.schema import PAYSIM_COLUMNS, PAYSIM_CSV_DTYPES

logger = logging.getLogger(__name__)

ProfileType = Literal["lightweight", "full"]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the raw PaySim CSV is unavailable on disk."""


class SchemaValidationError(ValueError):
    """Raised when required CSV columns are missing or unreadable."""


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Metadata and artifact locations produced by PaySim CSV ingestion."""

    dataset_name: str
    is_synthetic: bool
    disclosure: str
    profile: ProfileType
    source_path: str
    source_sha256: str
    source_size_bytes: int
    raw_rows_scanned: int
    retained_rows: int
    retained_steps_min: int
    retained_steps_max: int
    sampling_method: str
    sampling_notes: str
    interim_parquet_path: str
    metadata_path: str
    chunk_size: int
    duration_seconds: float
    python_version: str
    pandas_version: str
    pyarrow_version: str
    ingested_at_utc: str


def compute_file_sha256(file_path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while block := fh.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def inspect_csv_header(csv_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Inspect CSV header without loading rows; return (columns, missing, unexpected)."""
    header_df = pd.read_csv(csv_path, nrows=0)
    columns = [str(col).strip() for col in header_df.columns]
    missing = [col for col in PAYSIM_COLUMNS if col not in columns]
    unexpected = [col for col in columns if col not in PAYSIM_COLUMNS]
    return columns, missing, unexpected


def _coerce_chunk_types(chunk: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate and coerce chunk dtypes, counting any unparseable numeric cells."""
    invalid_type_counts: dict[str, int] = {}
    cleaned = chunk.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    for col in ("type", "nameOrig", "nameDest"):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    for col in ("step", "isFraud", "isFlaggedFraud"):
        if col in cleaned.columns:
            raw_non_null = cleaned[col].notna()
            parsed = pd.to_numeric(cleaned[col], errors="coerce")
            bad_mask = raw_non_null & parsed.isna()
            if bad_mask.any():
                invalid_type_counts[col] = int(bad_mask.sum())
            cleaned[col] = parsed

    for col in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        if col in cleaned.columns:
            raw_non_null = cleaned[col].notna()
            parsed = pd.to_numeric(cleaned[col], errors="coerce")
            bad_mask = raw_non_null & parsed.isna()
            if bad_mask.any():
                invalid_type_counts[col] = int(bad_mask.sum())
            cleaned[col] = parsed.astype("float64")

    return cleaned, invalid_type_counts


def ingest_paysim_csv(
    *,
    csv_path: str | Path,
    interim_dir: str | Path,
    metadata_dir: str | Path,
    profile: ProfileType = "lightweight",
    chunk_size: int = 100_000,
    max_rows: int | None = 250_000,
    disclosure: str = (
        "PaySim contains simulated mobile money transactions, "
        "not actual private banking records."
    ),
) -> IngestionResult:
    """Ingest PaySim CSV in chunks, optionally applying contiguous time-step sampling."""
    start = time.perf_counter()
    source = Path(csv_path)
    if not source.exists():
        raise DatasetNotFoundError(
            f"Raw PaySim dataset not found at '{source}'. "
            "Run scripts/download_dataset.py or place the CSV in data/raw/."
        )

    columns, missing, unexpected = inspect_csv_header(source)
    if missing:
        raise SchemaValidationError(f"Missing required PaySim columns: {missing}")
    if unexpected:
        logger.warning("Unexpected columns detected in CSV header: %s", unexpected)

    interim_out_dir = Path(interim_dir)
    meta_out_dir = Path(metadata_dir)
    interim_out_dir.mkdir(parents=True, exist_ok=True)
    meta_out_dir.mkdir(parents=True, exist_ok=True)

    sha256 = compute_file_sha256(source)
    size_bytes = source.stat().st_size
    interim_parquet = interim_out_dir / f"paysim_{profile}.parquet"
    if interim_parquet.exists():
        interim_parquet.unlink()

    raw_rows_scanned = 0
    retained_rows = 0
    min_step: int | None = None
    max_step: int | None = None
    writer: pq.ParquetWriter | None = None
    stop_after_step: int | None = None
    total_invalid_type_cells: dict[str, int] = {}

    # Stream raw strings/numbers safely so type errors are reported rather than crashing mid-read
    reader = pd.read_csv(
        source,
        chunksize=chunk_size,
        dtype={col: "object" for col in columns},
        keep_default_na=True,
        low_memory=False,
    )

    try:
        for chunk in reader:
            raw_rows_scanned += len(chunk)
            coerced, bad_counts = _coerce_chunk_types(chunk)
            for k, v in bad_counts.items():
                total_invalid_type_cells[k] = total_invalid_type_cells.get(k, 0) + v

            # Preserve only canonical columns in consistent order
            coerced = coerced[list(PAYSIM_COLUMNS)]

            if profile == "lightweight" and max_rows is not None:
                if stop_after_step is not None:
                    coerced = coerced[coerced["step"] <= stop_after_step]
                    if coerced.empty:
                        break
                elif retained_rows + len(coerced) >= max_rows:
                    remaining_budget = max(1, max_rows - retained_rows)
                    cutoff_step = int(coerced.iloc[remaining_budget - 1]["step"])
                    # Keep the complete contiguous step group up to cutoff_step
                    coerced = coerced[coerced["step"] <= cutoff_step]
                    stop_after_step = cutoff_step

            if coerced.empty:
                continue

            # Cast clean integer columns safely when no NaNs/parse errors exist
            for int_col, dtype_str in PAYSIM_CSV_DTYPES.items():
                if dtype_str.startswith("int") and not coerced[int_col].isna().any():
                    coerced[int_col] = coerced[int_col].astype(dtype_str)

            step_series = coerced["step"].dropna()
            if not step_series.empty:
                c_min = int(step_series.min())
                c_max = int(step_series.max())
                min_step = c_min if min_step is None else min(min_step, c_min)
                max_step = c_max if max_step is None else max(max_step, c_max)

            table = pa.Table.from_pandas(coerced, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(interim_parquet, table.schema, compression="snappy")
            else:
                # Align schema in case nullable float vs int occurred across chunks
                if table.schema != writer.schema:
                    table = table.cast(writer.schema)
            writer.write_table(table)
            retained_rows += len(coerced)

            if stop_after_step is not None and (
                max_step is not None and max_step >= stop_after_step
            ):
                # Continue scanning only if next chunk could still have steps <= stop_after_step
                last_chunk_max = pd.to_numeric(chunk["step"], errors="coerce").max()
                if pd.notna(last_chunk_max) and float(last_chunk_max) > stop_after_step:
                    break
    finally:
        if writer is not None:
            writer.close()

    if retained_rows == 0:
        raise SchemaValidationError("Dataset ingestion produced 0 retained rows.")

    if total_invalid_type_cells:
        logger.warning("Detected non-numeric values during ingestion: %s", total_invalid_type_cells)

    sampling_method = (
        "contiguous_earliest_time_step_groups"
        if profile == "lightweight"
        else "full_dataset_stream"
    )
    sampling_notes = (
        f"Retained complete contiguous time steps {min_step}..{max_step} "
        f"({retained_rows:,} rows of {raw_rows_scanned:,} scanned) to preserve "
        "temporal continuity and graph edges without breaking within-step transactions."
        if profile == "lightweight"
        else f"Processed full dataset ({retained_rows:,} rows) via chunked Parquet streaming."
    )

    duration = round(time.perf_counter() - start, 3)
    meta_path = meta_out_dir / "dataset_metadata.json"

    result = IngestionResult(
        dataset_name="paysim",
        is_synthetic=True,
        disclosure=disclosure,
        profile=profile,
        source_path=str(source),
        source_sha256=sha256,
        source_size_bytes=size_bytes,
        raw_rows_scanned=raw_rows_scanned,
        retained_rows=retained_rows,
        retained_steps_min=min_step or 0,
        retained_steps_max=max_step or 0,
        sampling_method=sampling_method,
        sampling_notes=sampling_notes,
        interim_parquet_path=str(interim_parquet),
        metadata_path=str(meta_path),
        chunk_size=chunk_size,
        duration_seconds=duration,
        python_version=platform.python_version(),
        pandas_version=pd.__version__,
        pyarrow_version=pa.__version__,
        ingested_at_utc=datetime.now(UTC).isoformat(),
    )

    payload: dict[str, Any] = asdict(result)
    payload["unexpected_columns"] = unexpected
    payload["invalid_type_cell_counts"] = total_invalid_type_cells
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Ingested PaySim (%s): retained=%d scanned=%d steps=%s..%s in %.2fs",
        profile,
        retained_rows,
        raw_rows_scanned,
        min_step,
        max_step,
        duration,
    )
    return result
