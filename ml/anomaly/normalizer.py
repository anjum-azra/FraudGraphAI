"""Training-only anomaly score normalizer mapping raw scores onto [0.0, 100.0]."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ScoreNormalizer:
    """Fits robust percentile bounds exclusively on Training raw anomaly scores.

    Higher raw scores MUST correspond to greater abnormality. Out-of-range
    values at inference are clipped safely to [0.0, 100.0]. Note: normalized
    scores are relative abnormality indices, NOT calibrated fraud probabilities.
    """

    low_quantile: float = 0.01
    high_quantile: float = 0.995
    min_bound_: float | None = None
    max_bound_: float | None = None
    train_p95_: float | None = None
    train_p99_: float | None = None
    train_p995_: float | None = None
    train_p999_: float | None = None

    def fit(self, raw_train_scores: np.ndarray) -> ScoreNormalizer:
        """Fit normalization bounds and training percentiles without using labels."""
        arr = np.asarray(raw_train_scores, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            self.min_bound_ = 0.0
            self.max_bound_ = 1.0
            self.train_p95_ = 0.0
            self.train_p99_ = 0.0
            self.train_p995_ = 0.0
            self.train_p999_ = 0.0
            return self

        lo = float(np.quantile(finite, self.low_quantile))
        hi = float(np.quantile(finite, self.high_quantile))
        if hi <= lo:
            hi = lo + 1.0
        self.min_bound_ = lo
        self.max_bound_ = hi

        normed = self.transform(finite)
        self.train_p95_ = round(float(np.percentile(normed, 95.0)), 4)
        self.train_p99_ = round(float(np.percentile(normed, 99.0)), 4)
        self.train_p995_ = round(float(np.percentile(normed, 99.5)), 4)
        self.train_p999_ = round(float(np.percentile(normed, 99.9)), 4)
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        """Map raw scores into [0.0, 100.0] while handling non-finite inputs safely."""
        if self.min_bound_ is None or self.max_bound_ is None:
            raise RuntimeError("ScoreNormalizer must be fitted before transform().")
        arr = np.asarray(raw_scores, dtype=np.float64).copy()
        arr = np.where(np.isfinite(arr), arr, self.min_bound_)
        scaled = 100.0 * (arr - self.min_bound_) / (self.max_bound_ - self.min_bound_)
        return np.clip(scaled, 0.0, 100.0)

    def to_dict(self) -> dict[str, float]:
        """Serialize fitted bounds and training percentiles for artifact metadata."""
        return {
            "low_quantile": self.low_quantile,
            "high_quantile": self.high_quantile,
            "min_bound": float(self.min_bound_ or 0.0),
            "max_bound": float(self.max_bound_ or 1.0),
            "train_p95": float(self.train_p95_ or 0.0),
            "train_p99": float(self.train_p99_ or 0.0),
            "train_p995": float(self.train_p995_ or 0.0),
            "train_p999": float(self.train_p999_ or 0.0),
        }
