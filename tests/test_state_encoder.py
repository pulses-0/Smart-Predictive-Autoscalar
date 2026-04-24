"""
Tests for the standalone state encoder.
"""
import math
import time

import numpy as np
import pytest

from rl_agent.state_encoder import encode_state, validate_state_vector
from rl_agent.metrics_collector import MetricsSnapshot


class TestEncodeState:
    def test_output_shape(self):
        metrics = MetricsSnapshot(
            cpu_utilization=0.65,
            memory_utilization=0.70,
            request_rate=500.0,
            timestamp=time.time(),
        )
        state = encode_state(metrics, current_replicas=3)
        assert state.shape == (7,), f"Expected (7,), got {state.shape}"

    def test_output_dtype(self):
        metrics = MetricsSnapshot(0.5, 0.5, 100.0, time.time())
        state = encode_state(metrics, current_replicas=3)
        assert state.dtype == np.float32

    def test_cpu_bounded(self):
        for cpu in [0.0, 0.5, 1.0, -0.5, 1.5]:
            metrics = MetricsSnapshot(cpu, 0.5, 100.0, time.time())
            state = encode_state(metrics, current_replicas=3)
            assert 0.0 <= state[0] <= 1.0, f"CPU {cpu} produced out-of-bounds value {state[0]}"

    def test_memory_bounded(self):
        for mem in [0.0, 0.5, 1.0, -0.5, 1.5]:
            metrics = MetricsSnapshot(0.5, mem, 100.0, time.time())
            state = encode_state(metrics, current_replicas=3)
            assert 0.0 <= state[1] <= 1.0, f"Memory {mem} produced out-of-bounds value {state[1]}"

    def test_rps_normalized(self):
        metrics = MetricsSnapshot(0.5, 0.5, 0.0, time.time())
        state = encode_state(metrics, current_replicas=3, request_rate_normalizer=1200.0)
        assert 0.0 <= state[2] <= 1.0

        metrics_high = MetricsSnapshot(0.5, 0.5, 2400.0, time.time())
        state_high = encode_state(metrics_high, current_replicas=3, request_rate_normalizer=1200.0)
        assert state_high[2] == 1.0, "RPS above normalizer should clamp to 1.0"

    def test_replicas_normalized(self):
        state_min = encode_state(
            MetricsSnapshot(0.5, 0.5, 100.0, time.time()),
            current_replicas=1, max_replicas=20,
        )
        assert state_min[3] == pytest.approx(0.05, abs=1e-6)

        state_max = encode_state(
            MetricsSnapshot(0.5, 0.5, 100.0, time.time()),
            current_replicas=20, max_replicas=20,
        )
        assert state_max[3] == pytest.approx(1.0, abs=1e-6)

        state_mid = encode_state(
            MetricsSnapshot(0.5, 0.5, 100.0, time.time()),
            current_replicas=10, max_replicas=20,
        )
        assert state_mid[3] == pytest.approx(0.5, abs=1e-6)

    def test_time_features_range(self):
        metrics = MetricsSnapshot(0.5, 0.5, 100.0, time.time())
        state = encode_state(metrics, current_replicas=3)
        assert 0.0 <= state[4] <= 1.0, f"hour_sin={state[4]} out of bounds"
        assert 0.0 <= state[5] <= 1.0, f"hour_cos={state[5]} out of bounds"
        assert 0.0 <= state[6] <= 1.0, f"day_of_week={state[6]} out of bounds"

    def test_time_features_cycle(self):
        metrics = MetricsSnapshot(0.5, 0.5, 100.0, time.time())
        state_00h = encode_state(metrics, current_replicas=3, timezone_str="UTC")
        assert isinstance(state_00h[4], (float, np.floating))
        assert isinstance(state_00h[5], (float, np.floating))

    def test_time_features_different_timezones(self):
        metrics = MetricsSnapshot(0.5, 0.5, 100.0, time.time())
        state_utc = encode_state(metrics, current_replicas=3, timezone_str="UTC")
        state_unknown = encode_state(metrics, current_replicas=3, timezone_str="Invalid/Zone")
        assert state_utc.shape == state_unknown.shape == (7,)

    def test_metrics_none_uses_fallback(self):
        state = encode_state(None, current_replicas=3)
        assert state.shape == (7,)
        assert state[0] == 0.5
        assert state[1] == 0.5
        assert state[2] == 0.25

    def test_clamp_on_known_bounds(self):
        metrics = MetricsSnapshot(0.8, 0.85, 600.0, time.time())
        state = encode_state(metrics, current_replicas=15, request_rate_normalizer=1200.0)
        assert all(0.0 <= v <= 1.0 for v in state), f"Some value out of bounds: {state}"


class TestValidateStateVector:
    def test_valid_vector_passes(self):
        state = np.array([0.65, 0.70, 0.5, 0.15, 0.5, 0.5, 0.3], dtype=np.float32)
        valid, err = validate_state_vector(state)
        assert valid is True
        assert err is None

    def test_wrong_shape_fails(self):
        state = np.array([0.65, 0.70, 0.5, 0.15, 0.5, 0.5], dtype=np.float32)
        valid, err = validate_state_vector(state)
        assert valid is False
        assert "shape" in err.lower()

    def test_wrong_dtype_fails(self):
        state = np.array([0.65, 0.70, 0.5, 0.15, 0.5, 0.5, 0.3], dtype=np.float64)
        valid, err = validate_state_vector(state)
        assert valid is False
        assert "dtype" in err.lower()

    def test_nan_fails(self):
        state = np.array([0.65, float("nan"), 0.5, 0.15, 0.5, 0.5, 0.3], dtype=np.float32)
        valid, err = validate_state_vector(state)
        assert valid is False
        assert "nan" in err.lower()

    def test_slightly_out_of_bounds_fails(self):
        state = np.array([0.65, 0.70, 0.5, 0.15, 0.5, 0.5, 1.02], dtype=np.float32)
        valid, err = validate_state_vector(state)
        assert valid is False
        assert "bounds" in err.lower()

    def test_not_numpy_array_fails(self):
        valid, err = validate_state_vector([0.65, 0.70, 0.5, 0.15, 0.5, 0.5, 0.3])
        assert valid is False
        assert "numpy" in err.lower()
