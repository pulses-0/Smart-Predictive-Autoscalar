"""
Standalone live state encoder for the RL Autoscaler.

Produces the same 7-feature state vector used during training:
  [cpu_util, mem_util, rps_norm, replicas_norm, hour_sin, hour_cos, day_of_week_norm]

This is a pure function — no side effects, no internal state, no Gymnasium dependencies.
"""
import math
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np

from .metrics_collector import MetricsSnapshot


def encode_state(
    metrics: Optional[MetricsSnapshot],
    current_replicas: int,
    max_replicas: int = 20,
    request_rate_normalizer: float = 1200.0,
    timezone_str: str = "UTC",
) -> np.ndarray:
    """
    Encode live metrics and replica count into a 7-feature state vector.

    All outputs are clamped to [0.0, 1.0] to ensure stability when
    feeding into the neural network.

    Args:
        metrics: MetricsSnapshot from the collector. May be None if metrics
            are unavailable (caller should handle fallback values).
        current_replicas: Current replica count from the cluster.
        max_replicas: Upper bound for replica count (used for normalization).
        request_rate_normalizer: Divisor for normalizing request rate.
        timezone_str: Timezone for computing wall-clock time features.

    Returns:
        np.ndarray of shape (7,), dtype np.float32, with all values in [0.0, 1.0].
    """
    now = datetime.now(tz=timezone.utc)
    if timezone_str != "UTC":
        try:
            from datetime import tzinfo
            import zoneinfo
            tz: Optional[zoneinfo.ZoneInfo] = zoneinfo.ZoneInfo(timezone_str)
            now = datetime.now(tz=tz)
        except Exception:
            pass

    hour = now.hour + now.minute / 60.0

    cpu = _clamp(metrics.cpu_utilization, 0.0, 1.0) if metrics and metrics.cpu_utilization is not None else 0.5
    mem = _clamp(metrics.memory_utilization, 0.0, 1.0) if metrics and metrics.memory_utilization is not None else 0.5
    rps_norm = _clamp(
        (metrics.request_rate / request_rate_normalizer) if metrics and metrics.request_rate is not None else 0.25,
        0.0,
        1.0,
    )
    replicas_norm = _clamp(current_replicas / max_replicas, 0.0, 1.0)
    hour_sin = (math.sin(2 * math.pi * hour / 24) + 1.0) / 2.0
    hour_cos = (math.cos(2 * math.pi * hour / 24) + 1.0) / 2.0
    day_norm = now.weekday() / 6.0

    return np.array(
        [cpu, mem, rps_norm, replicas_norm, hour_sin, hour_cos, day_norm],
        dtype=np.float32,
    )


def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, float(value)))


def validate_state_vector(state: np.ndarray) -> Tuple[bool, Optional[str]]:
    """
    Validate a state vector for safety before inference.

    Args:
        state: The encoded state vector.

    Returns:
        (is_valid, error_message) tuple. error_message is None if valid.
    """
    if not isinstance(state, np.ndarray):
        return False, f"Expected numpy array, got {type(state).__name__}"

    if state.shape != (7,):
        return False, f"Expected shape (7,), got {state.shape}"

    if state.dtype != np.float32:
        return False, f"Expected dtype float32, got {state.dtype}"

    if np.any(np.isnan(state)):
        return False, "State vector contains NaN values"

    if np.any(state < -0.01) or np.any(state > 1.01):
        return False, f"State vector out of bounds: min={state.min():.4f}, max={state.max():.4f}"

    return True, None
