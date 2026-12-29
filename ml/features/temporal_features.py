"""Simulated temporal and cyclical hour-of-day features (no invented calendar dates)."""

from __future__ import annotations

import math


def extract_temporal_features(*, step: int, min_train_step: int = 1) -> dict[str, float]:
    """Compute simulation step, elapsed hours, and 24-hour cyclical sine/cosine features."""
    s = max(int(step), 1)
    hour_of_day = s % 24
    day_index = (s - 1) // 24
    angle = (2.0 * math.pi * hour_of_day) / 24.0
    return {
        "simulated_step": float(s),
        "elapsed_simulation_hours": float(max(0, s - min_train_step)),
        "simulated_hour_of_day": float(hour_of_day),
        "simulated_day_index": float(day_index),
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
    }
