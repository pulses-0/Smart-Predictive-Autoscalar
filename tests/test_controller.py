"""
Tests for the live RL controller.

Uses pytest with mocks to test controller behavior without
requiring a real cluster, Prometheus, or Firebase.
"""
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rl_agent.agent import PPOAgent
from rl_agent.config import Config, AgentConfig, EnvironmentConfig, ControllerConfig
from rl_agent.metrics_collector import MetricsSnapshot
from rl_agent.scaler import ScalingDecision
from rl_agent.state_encoder import encode_state


class TestControllerSuppressionRules:
    """Unit tests for controller suppression logic."""

    @pytest.fixture
    def cfg(self):
        c = ControllerConfig()
        c.policy_min_confidence = 0.35
        c.cooldown_seconds = 60
        c.max_consecutive_failures = 3
        return c

    def _make_state(self, **kwargs):
        from rl_agent.controller import ControllerState
        s = ControllerState()
        for k, v in kwargs.items():
            setattr(s, k, v)
        return s

    def _apply(self, state, raw_action_idx, confidence, cfg):
        from rl_agent.controller import apply_suppression, ACTION_NAMES
        raw_action_name = ACTION_NAMES[raw_action_idx]
        return apply_suppression(state, raw_action_idx, raw_action_name, confidence, cfg)

    def test_degraded_mode_forces_maintain(self, cfg):
        state = self._make_state(degraded=True)
        action, suppressed, reason = self._apply(state, 2, 0.9, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "degraded_mode"

    def test_consecutive_failures_forces_maintain(self, cfg):
        state = self._make_state(consecutive_metric_failures=5)
        action, suppressed, reason = self._apply(state, 2, 0.9, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "degraded_mode"

    def test_cooldown_active_forces_maintain(self, cfg):
        state = self._make_state(last_scale_time=time.time() - 30)
        action, suppressed, reason = self._apply(state, 2, 0.9, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "cooldown_active"

    def test_low_confidence_forces_maintain(self, cfg):
        state = self._make_state()
        action, suppressed, reason = self._apply(state, 2, 0.30, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "low_confidence"

    def test_oscillation_detected_forces_maintain(self, cfg):
        state = self._make_state(last_two_actions=["MAINTAIN", "SCALE_UP"])
        action, suppressed, reason = self._apply(state, 0, 0.9, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "oscillation_detected"
        assert state.oscillation_suppress_count == 3

    def test_oscillation_suppress_decrements(self, cfg):
        state = self._make_state(oscillation_suppress_count=2, last_two_actions=["SCALE_UP", "MAINTAIN"])
        action, suppressed, reason = self._apply(state, 2, 0.9, cfg)
        assert action == "MAINTAIN"
        assert suppressed is True
        assert reason == "oscillation_detected"
        assert state.oscillation_suppress_count == 1

    def test_no_suppression_normal_case(self, cfg):
        state = self._make_state()
        action, suppressed, reason = self._apply(state, 2, 0.8, cfg)
        assert action == "SCALE_UP"
        assert suppressed is False
        assert reason is None

    def test_maintain_never_suppressed(self, cfg):
        state = self._make_state(last_scale_time=time.time() - 30)
        action, suppressed, reason = self._apply(state, 1, 0.5, cfg)
        assert action == "MAINTAIN"
        assert suppressed is False

    def test_confidence_boundary(self, cfg):
        state = self._make_state()
        action, suppressed, _ = self._apply(state, 2, 0.35, cfg)
        assert action == "SCALE_UP"
        assert suppressed is False

        action_low, suppressed_low, _ = self._apply(state, 2, 0.34, cfg)
        assert action_low == "MAINTAIN"
        assert suppressed_low is True


class TestComputeDesiredReplicas:
    def _compute(self, action, current, min_r=1, max_r=20):
        from rl_agent.controller import compute_desired_replicas
        return compute_desired_replicas(action, current, min_r, max_r)

    def test_scale_up_increases(self):
        assert self._compute("SCALE_UP", 3) == 4
        assert self._compute("SCALE_UP", 10) == 11

    def test_scale_down_decreases(self):
        assert self._compute("SCALE_DOWN", 5) == 4
        assert self._compute("SCALE_DOWN", 1) == 1

    def test_maintain_keeps(self):
        assert self._compute("MAINTAIN", 7) == 7

    def test_respects_max_replicas(self):
        assert self._compute("SCALE_UP", 20, max_r=20) == 20

    def test_respects_min_replicas(self):
        assert self._compute("SCALE_DOWN", 1, min_r=1) == 1


class TestShadowModeNeverScales:
    """Integration-style test verifying shadow mode never calls scaler.scale()."""

    @pytest.fixture
    def mock_agent(self):
        agent = MagicMock(spec=PPOAgent)
        probs = np.array([0.1, 0.1, 0.8], dtype=np.float32)
        agent.get_action_probs.return_value = probs
        agent.select_action.return_value = (2, -1.0, 0.5)
        return agent

    @pytest.fixture
    def mock_collector(self):
        collector = MagicMock()
        collector.collect.return_value = MetricsSnapshot(
            cpu_utilization=0.78,
            memory_utilization=0.65,
            request_rate=800.0,
            timestamp=time.time(),
        )
        return collector

    @pytest.fixture
    def mock_scaler(self):
        scaler = MagicMock()
        scaler.get_current_replicas.return_value = 3
        scaler.scale.return_value = True
        return scaler

    @pytest.fixture
    def mock_firebase(self):
        fb = MagicMock()
        fb.push_decision.return_value = None
        fb.push_metrics.return_value = None
        fb.update_health.return_value = None
        return fb

    @pytest.fixture
    def cfg(self):
        c = Config()
        c.controller.mode = "shadow"
        c.controller.loop_interval_seconds = 1
        c.env.min_replicas = 1
        c.env.max_replicas = 20
        return c

    def test_shadow_mode_never_invokes_scaler_scale(self, mock_agent, mock_collector, mock_scaler, mock_firebase, cfg):
        from rl_agent.controller import run_iteration, ControllerState

        state = ControllerState()
        state.last_known_replicas = 3

        result = run_iteration(
            mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg
        )

        assert result is True
        mock_scaler.scale.assert_not_called()
        assert mock_firebase.push_decision.called
        decision_payload = mock_firebase.push_decision.call_args[0][0]
        assert decision_payload["mode"] == "shadow"

    def test_shadow_mode_emits_shadow_in_payload(self, mock_agent, mock_collector, mock_scaler, mock_firebase, cfg):
        from rl_agent.controller import run_iteration, ControllerState

        state = ControllerState()
        result = run_iteration(
            mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg
        )

        assert result is True
        call_kwargs = mock_firebase.push_decision.call_args[0][0]
        assert call_kwargs["mode"] == "shadow"


class TestControllerStartup:
    """Tests for controller initialization and startup behavior."""

    def test_fatal_exit_if_checkpoint_missing(self):
        from rl_agent.controller import load_checkpoint, ControllerConfig
        import sys

        cfg = ControllerConfig(checkpoint_path="/nonexistent/path/model.pt")
        agent_cfg = AgentConfig()

        with pytest.raises(SystemExit) as exc_info:
            load_checkpoint(cfg.checkpoint_path, agent_cfg)
        assert exc_info.value.code == 1

    def test_load_checkpoint_success(self, tmp_path):
        from rl_agent.controller import load_checkpoint
        import torch

        agent_cfg = AgentConfig(state_dim=7, action_dim=3, hidden_dim=32)

        from rl_agent.agent import ActorCritic
        import torch.optim as optim
        net = ActorCritic(state_dim=7, action_dim=3, hidden_dim=32)
        optimizer = optim.Adam(net.parameters(), lr=3e-4)
        ckpt_path = tmp_path / "test.pt"
        torch.save({
            "network_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": agent_cfg,
        }, ckpt_path)

        loaded = load_checkpoint(str(ckpt_path), agent_cfg)
        assert isinstance(loaded, PPOAgent)

        probs = loaded.get_action_probs(np.random.randn(7).astype(np.float32))
        assert probs.shape == (3,)
        assert abs(probs.sum() - 1.0) < 1e-5


class TestMetricsFallback:
    """Tests for metrics unavailability handling."""

    def test_none_metrics_uses_fallback_state(self):
        state = encode_state(None, current_replicas=3)
        assert state.shape == (7,)
        assert state[0] == 0.5
        assert state[1] == 0.5

    def test_partial_metrics_still_produces_state(self):
        partial = MetricsSnapshot(
            cpu_utilization=0.75,
            memory_utilization=None,
            request_rate=600.0,
            timestamp=time.time(),
        )
        state = encode_state(partial, current_replicas=5)
        assert state.shape == (7,)


class TestControllerCooldown:
    """Tests for cooldown tracking."""

    def test_cooldown_not_active_initially(self):
        from rl_agent.controller import is_cooldown_active, ControllerState
        state = ControllerState()
        assert is_cooldown_active(state, 60) is False

    def test_cooldown_active_shortly_after_scale(self):
        from rl_agent.controller import is_cooldown_active, ControllerState
        state = ControllerState()
        state.last_scale_time = time.time() - 30
        assert is_cooldown_active(state, 60) is True

    def test_cooldown_inactive_after_cooldown_period(self):
        from rl_agent.controller import is_cooldown_active, ControllerState
        state = ControllerState()
        state.last_scale_time = time.time() - 120
        assert is_cooldown_active(state, 60) is False

    def test_cooldown_remaining_calculation(self):
        from rl_agent.controller import get_cooldown_remaining, ControllerState
        state = ControllerState()
        state.last_scale_time = time.time() - 45
        remaining = get_cooldown_remaining(state, 60)
        assert 14.0 <= remaining <= 16.0


class TestControllerCleanupPass:
    """Tests for the Phase 1 cleanup pass requirements."""

    def test_default_config_not_simulate(self):
        from rl_agent.controller import build_config
        args = MagicMock()
        args.simulate = False
        args.checkpoint = None
        args.interval = None
        args.cooldown = None
        args.confidence = None
        args.log_level = None
        args.mode = "shadow"
        
        cfg = build_config(args)
        assert cfg.simulate is False

    def test_simulate_override(self):
        from rl_agent.controller import build_config
        args = MagicMock()
        args.simulate = True
        args.checkpoint = None
        args.interval = None
        args.cooldown = None
        args.confidence = None
        args.log_level = None
        args.mode = "shadow"
        
        cfg = build_config(args)
        assert cfg.simulate is True

    @patch("rl_agent.controller.PrometheusCollector")
    @patch("rl_agent.controller.SyntheticCollector")
    def test_init_collector_logic(self, mock_synthetic, mock_prom):
        from rl_agent.controller import init_collector
        cfg = Config()
        
        cfg.simulate = True
        init_collector(cfg)
        mock_synthetic.assert_called_once()
        
        cfg.simulate = False
        init_collector(cfg)
        mock_prom.assert_called_once()

    def test_init_scaler_sets_dry_run_for_shadow_mode(self):
        from rl_agent.controller import init_scaler

        cfg = Config()
        cfg.controller.mode = "shadow"

        scaler = init_scaler(cfg)

        # Shadow mode sets dry_run=True as an extra safety layer.
        # Replica reads (get_current_replicas) are unaffected by dry_run.
        assert scaler.dry_run is True

    def test_run_iteration_uses_freshness_and_retry(self):
        from rl_agent.controller import run_iteration, ControllerState
        
        mock_agent = MagicMock()
        mock_agent.get_action_probs.return_value = np.array([0.1, 0.8, 0.1])
        
        mock_collector = MagicMock()
        # Should call collect_with_freshness
        mock_collector.collect_with_freshness.return_value = (
            MetricsSnapshot(0.5, 0.5, 100.0, time.time()), True
        )
        
        mock_scaler = MagicMock()
        # Should call get_current_replicas_with_retry
        mock_scaler.get_current_replicas_with_retry.return_value = 3
        
        mock_firebase = MagicMock()
        state = ControllerState(last_known_replicas=3)
        cfg = Config()
        
        run_iteration(mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg)
        
        mock_collector.collect_with_freshness.assert_called_once()
        mock_scaler.get_current_replicas_with_retry.assert_called_once_with(max_retries=1)

    def test_replica_drift_detection(self, caplog):
        from rl_agent.controller import run_iteration, ControllerState
        import logging
        
        mock_agent = MagicMock()
        mock_agent.get_action_probs.return_value = np.array([0.1, 0.8, 0.1])
        mock_collector = MagicMock()
        mock_collector.collect_with_freshness.return_value = (
            MetricsSnapshot(0.5, 0.5, 100.0, time.time()), True
        )
        
        mock_scaler = MagicMock()
        # Simulate drift: last_known=3, but observed=5
        mock_scaler.get_current_replicas_with_retry.return_value = 5
        
        mock_firebase = MagicMock()
        state = ControllerState(last_known_replicas=3)
        # last_two_actions[1] must be non-None to trigger drift log
        state.last_two_actions = [None, "MAINTAIN"]
        
        cfg = Config()
        
        with caplog.at_level(logging.INFO):
            run_iteration(mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg)
            
        assert "Replica drift detected: expected 3, observed 5" in caplog.text
        assert state.last_known_replicas == 5


class TestDryRunMode:
    """Tests for Phase 2 dry-run mode behavior."""

    @pytest.fixture
    def mock_agent(self):
        agent = MagicMock(spec=PPOAgent)
        # High confidence SCALE_UP to avoid suppression
        probs = np.array([0.05, 0.05, 0.9], dtype=np.float32)
        agent.get_action_probs.return_value = probs
        return agent

    @pytest.fixture
    def mock_collector(self):
        collector = MagicMock()
        collector.collect.return_value = MetricsSnapshot(
            cpu_utilization=0.82,
            memory_utilization=0.70,
            request_rate=900.0,
            timestamp=time.time(),
        )
        return collector

    @pytest.fixture
    def mock_scaler(self):
        scaler = MagicMock()
        scaler.get_current_replicas.return_value = 3
        scaler.scale.return_value = True
        return scaler

    @pytest.fixture
    def mock_firebase(self):
        fb = MagicMock()
        fb.push_decision.return_value = None
        fb.push_metrics.return_value = None
        fb.update_health.return_value = None
        return fb

    def test_dry_run_mode_calls_scaler_scale(self, mock_agent, mock_collector, mock_scaler, mock_firebase):
        """In dry-run mode, scaler.scale() should be called for unsuppressed scaling actions."""
        from rl_agent.controller import run_iteration, ControllerState

        cfg = Config()
        cfg.controller.mode = "dry-run"
        cfg.env.min_replicas = 1
        cfg.env.max_replicas = 20

        state = ControllerState()
        state.last_known_replicas = 3

        result = run_iteration(
            mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg
        )

        assert result is True
        mock_scaler.scale.assert_called_once()
        # Verify the decision passed to scale has the correct action
        decision_arg = mock_scaler.scale.call_args[0][0]
        assert decision_arg.action == "SCALE_UP"
        assert decision_arg.new_replicas == 4

    def test_dry_run_mode_emits_dry_run_in_payload(self, mock_agent, mock_collector, mock_scaler, mock_firebase):
        """Dry-run mode should emit 'dry-run' as the mode in telemetry."""
        from rl_agent.controller import run_iteration, ControllerState

        cfg = Config()
        cfg.controller.mode = "dry-run"

        state = ControllerState()
        state.last_known_replicas = 3

        run_iteration(mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg)

        payload = mock_firebase.push_decision.call_args[0][0]
        assert payload["mode"] == "dry-run"

    def test_dry_run_mode_logs_dry_run_message(self, mock_agent, mock_collector, mock_scaler, mock_firebase, caplog):
        """Dry-run mode should log the DRY-RUN message."""
        from rl_agent.controller import run_iteration, ControllerState
        import logging

        cfg = Config()
        cfg.controller.mode = "dry-run"
        cfg.env.min_replicas = 1
        cfg.env.max_replicas = 20

        state = ControllerState()
        state.last_known_replicas = 3

        with caplog.at_level(logging.INFO):
            run_iteration(mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg)

        assert "DRY-RUN: would scale from 3 to 4 replicas" in caplog.text

    def test_init_scaler_dry_run_flag_by_mode(self):
        """init_scaler should set dry_run based on controller mode."""
        from rl_agent.controller import init_scaler

        cfg = Config()

        cfg.controller.mode = "shadow"
        scaler = init_scaler(cfg)
        assert scaler.dry_run is True

        cfg.controller.mode = "dry-run"
        scaler = init_scaler(cfg)
        assert scaler.dry_run is True

        cfg.controller.mode = "active"
        scaler = init_scaler(cfg)
        assert scaler.dry_run is False

    def test_shadow_mode_still_never_calls_scale(self, mock_agent, mock_collector, mock_scaler, mock_firebase):
        """Regression: shadow mode must still never call scaler.scale()."""
        from rl_agent.controller import run_iteration, ControllerState

        cfg = Config()
        cfg.controller.mode = "shadow"
        cfg.env.min_replicas = 1
        cfg.env.max_replicas = 20

        state = ControllerState()
        state.last_known_replicas = 3

        run_iteration(mock_agent, mock_collector, mock_scaler, mock_firebase, state, cfg)

        mock_scaler.scale.assert_not_called()
