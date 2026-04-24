"""
Live RL Autoscaler Controller.

Runs a continuous control loop that:
  - Polls metrics from Prometheus (or synthetic fallback)
  - Reads current replica count from the cluster
  - Encodes live state and runs deterministic PPO inference
  - Applies suppression rules (shadow mode, cooldown, low confidence, etc.)
  - Emits telemetry to Firebase RTDB
  - Executes scaling decisions based on mode (shadow/dry-run/active)

Modes:
  shadow  - observe only, never call scaler (default)
  dry-run - simulate scaling via scaler dry-run, no cluster mutation
  active  - execute real scaling against the cluster

Usage:
    python -m rl_agent.controller --mode shadow
    python -m rl_agent.controller --mode dry-run --simulate
    python -m rl_agent.controller --mode active
"""
import argparse
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .agent import PPOAgent
from .config import Config, AgentConfig, EnvironmentConfig, InfraConfig, FirebaseConfig, ControllerConfig
from .metrics_collector import (
    MetricsSnapshot,
    PrometheusCollector,
    SyntheticCollector,
    create_collector,
)
from .scaler import K3sScaler, ScalingDecision
from .state_encoder import encode_state, validate_state_vector
from firebase_bridge.sync import FirebaseSync

logger = logging.getLogger(__name__)

ACTION_NAMES = {0: "SCALE_DOWN", 1: "MAINTAIN", 2: "SCALE_UP"}


@dataclass
class ControllerState:
    last_metrics: Optional[MetricsSnapshot] = None
    last_known_replicas: int = 1
    consecutive_metric_failures: int = 0
    consecutive_k8s_failures: int = 0
    last_scale_time: Optional[float] = None
    oscillation_suppress_count: int = 0
    last_two_actions: list = field(default_factory=lambda: [None, None])
    degraded: bool = False
    running: bool = True


def parse_args():
    parser = argparse.ArgumentParser(description="RL Autoscaler Live Controller")
    parser.add_argument(
        "--mode",
        type=str,
        default=os.getenv("CONTROLLER_MODE", "shadow"),
        choices=["shadow", "dry-run", "active"],
        help="Controller mode: shadow, dry-run, active (default: shadow)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        default=False,
        help="Use synthetic metrics instead of Prometheus",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (overrides env var)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Loop interval in seconds (overrides env var)",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=None,
        help="Cooldown seconds (overrides env var)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Min confidence threshold (overrides env var)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Log level (overrides env var)",
    )
    return parser.parse_args()


def build_config(args) -> Config:
    cfg = Config()
    if args.simulate:
        cfg.simulate = True
    if args.checkpoint:
        cfg.controller.checkpoint_path = args.checkpoint
    if args.interval is not None:
        cfg.controller.loop_interval_seconds = args.interval
    if args.cooldown is not None:
        cfg.controller.cooldown_seconds = args.cooldown
    if args.confidence is not None:
        cfg.controller.policy_min_confidence = args.confidence
    if args.log_level:
        cfg.controller.log_level = args.log_level.upper()
    cfg.controller.mode = args.mode
    return cfg


def init_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def load_checkpoint(path: str, agent_config: AgentConfig) -> PPOAgent:
    if not os.path.exists(path):
        logger.fatal("Checkpoint not found at: %s", path)
        sys.exit(1)
    agent = PPOAgent(agent_config)
    try:
        agent.load(path)
        logger.info("Checkpoint loaded: %s", path)
        return agent
    except Exception as e:
        logger.fatal("Failed to load checkpoint: %s", e)
        sys.exit(1)


def init_collector(cfg: Config):
    if cfg.simulate:
        logger.info("Using SYNTHETIC metrics collector")
        return SyntheticCollector()
    logger.info("Using PROMETHEUS collector at %s", cfg.infra.prometheus_url)
    return PrometheusCollector(cfg.infra.prometheus_url)


def init_scaler(cfg: Config) -> K3sScaler:
    # In active mode, dry_run=False allows real scaling.
    # In shadow/dry-run modes, dry_run=True ensures scaler.scale() only logs.
    # Replica reads (get_current_replicas) are unaffected by dry_run.
    return K3sScaler(
        deployment=cfg.infra.target_deployment,
        namespace=cfg.infra.target_namespace,
        kubeconfig=cfg.infra.kubeconfig_path,
        dry_run=(cfg.controller.mode != "active"),
    )


def init_firebase(cfg: Config) -> FirebaseSync:
    return FirebaseSync(
        service_account_path=cfg.firebase.service_account_path,
        database_url=cfg.firebase.database_url,
        project_id=cfg.firebase.project_id,
    )


def is_cooldown_active(state: ControllerState, cooldown_seconds: int) -> bool:
    if state.last_scale_time is None:
        return False
    return (time.time() - state.last_scale_time) < cooldown_seconds


def get_cooldown_remaining(state: ControllerState, cooldown_seconds: int) -> float:
    if state.last_scale_time is None:
        return 0.0
    return max(0.0, cooldown_seconds - (time.time() - state.last_scale_time))


def update_cooldown(state: ControllerState, timestamp: float):
    state.last_scale_time = timestamp


def is_oscillating(state: ControllerState, current_action: str) -> bool:
    if state.last_two_actions[0] is None or state.last_two_actions[1] is None:
        return False
    prev = state.last_two_actions[1]
    opposites = {("SCALE_UP", "SCALE_DOWN"), ("SCALE_DOWN", "SCALE_UP")}
    return (prev, current_action) in opposites


def apply_suppression(
    state: ControllerState,
    raw_action: int,
    raw_action_name: str,
    confidence: float,
    cfg: ControllerConfig,
) -> tuple[str, bool, Optional[str]]:
    """
    Apply suppression rules and return (final_action, suppressed, reason).

    MAINTAIN is never suppressed by cooldown (it is a no-op).
    """
    if raw_action_name == "MAINTAIN":
        return raw_action_name, False, None

    if state.oscillation_suppress_count > 0:
        state.oscillation_suppress_count -= 1
        return "MAINTAIN", True, "oscillation_detected"

    if state.degraded or state.consecutive_metric_failures >= cfg.max_consecutive_failures:
        return "MAINTAIN", True, "degraded_mode"

    if is_cooldown_active(state, cfg.cooldown_seconds):
        return "MAINTAIN", True, "cooldown_active"

    if confidence < cfg.policy_min_confidence:
        return "MAINTAIN", True, "low_confidence"

    if is_oscillating(state, raw_action_name):
        state.oscillation_suppress_count = 3
        return "MAINTAIN", True, "oscillation_detected"

    return raw_action_name, False, None


def compute_desired_replicas(
    action: str,
    current_replicas: int,
    min_replicas: int,
    max_replicas: int,
) -> int:
    if action == "SCALE_DOWN":
        return max(min_replicas, current_replicas - 1)
    if action == "SCALE_UP":
        return min(max_replicas, current_replicas + 1)
    return current_replicas


def emit_decision(
    firebase: FirebaseSync,
    decision: ScalingDecision,
    suppressed: bool,
    suppression_reason: Optional[str],
    mode: str,
    state_vector: np.ndarray,
    action_probs: np.ndarray,
    cooldown_remaining: float,
):
    payload = decision.to_dict()
    payload["suppressed"] = suppressed
    payload["suppression_reason"] = suppression_reason
    payload["mode"] = mode
    payload["cooldown_remaining_seconds"] = round(cooldown_remaining, 1) if cooldown_remaining > 0 else None
    payload["state_vector"] = [round(float(v), 4) for v in state_vector]
    if suppressed or confidence_low(action_probs):
        payload["action_probs"] = [round(float(p), 4) for p in action_probs]
    payload["scaler_success"] = None
    payload["error"] = None
    firebase.push_decision(payload)


def confidence_low(probs: np.ndarray) -> bool:
    return bool(max(probs) < 0.5)


def emit_metrics(firebase: FirebaseSync, metrics: Optional[MetricsSnapshot], replicas: int):
    if metrics is None:
        return
    payload = metrics.to_dict()
    payload["replicas"] = replicas
    firebase.push_metrics(payload)


def emit_health(
    firebase: FirebaseSync,
    cfg: ControllerConfig,
    state: ControllerState,
    metrics: Optional[MetricsSnapshot],
    replicas: int,
):
    health_data = {
        "status": "degraded" if state.degraded else cfg.mode,
        "mode": cfg.mode,
        "controller_version": cfg.version,
        "checkpoint_loaded": cfg.checkpoint_path,
        "loop_interval_seconds": cfg.loop_interval_seconds,
        "cooldown_seconds": cfg.cooldown_seconds,
        "consecutive_metric_failures": state.consecutive_metric_failures,
        "consecutive_k8s_failures": state.consecutive_k8s_failures,
        "current_replicas": replicas,
        "current_cpu": metrics.cpu_utilization if metrics else None,
        "current_rps": metrics.request_rate if metrics else None,
        "last_heartbeat": time.time(),
        "last_heartbeat_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    firebase.update_health(health_data.get("status", "healthy"), health_data)


def log_decision(
    raw_action_name: str,
    final_action: str,
    suppressed: bool,
    suppression_reason: Optional[str],
    replicas: int,
    desired: int,
    confidence: float,
    metrics: Optional[MetricsSnapshot],
    reason: str = "",
):
    if suppressed:
        logger.info(
            "SUPPRESSED: %s -> MAINTAIN (%s) | replicas=%d | cpu=%s | conf=%.3f | reason=%s",
            raw_action_name,
            suppression_reason,
            replicas,
            f"{metrics.cpu_utilization:.2f}" if metrics else "N/A",
            confidence,
            reason,
        )
    else:
        logger.info(
            "DECISION: %s | %d -> %d replicas | confidence=%.3f | cpu=%s | rps=%s | reason=%s",
            final_action,
            replicas,
            desired,
            confidence,
            f"{metrics.cpu_utilization:.2f}" if metrics else "N/A",
            f"{metrics.request_rate:.0f}" if metrics else "N/A",
            reason,
        )


def run_iteration(
    agent: PPOAgent,
    collector,
    scaler: K3sScaler,
    firebase: FirebaseSync,
    state: ControllerState,
    cfg: Config,
) -> bool:
    current_time = time.time()

    metrics = None
    try:
        if hasattr(collector, "collect_with_freshness"):
            freshness_result = collector.collect_with_freshness(
                max_age_seconds=cfg.controller.metrics_max_age_seconds,
                retry_count=1,
            )
            if isinstance(freshness_result, tuple) and len(freshness_result) == 2:
                metrics, is_fresh = freshness_result
                if not is_fresh:
                    metrics = None
            else:
                metrics = collector.collect()
        else:
            metrics = collector.collect()
    except Exception as e:
        logger.warning("Metrics collection failed: %s", e)

    if metrics is not None:
        state.last_metrics = metrics
        state.consecutive_metric_failures = 0
        if not state.degraded and state.consecutive_metric_failures < cfg.controller.max_consecutive_failures:
            state.degraded = False
    else:
        state.consecutive_metric_failures += 1
        metrics = state.last_metrics
        logger.warning(
            "Metrics unavailable (attempt %d/%d)",
            state.consecutive_metric_failures,
            cfg.controller.max_consecutive_failures,
        )
        if state.consecutive_metric_failures >= cfg.controller.max_consecutive_failures:
            state.degraded = True
            logger.warning("Entering DEGRADED mode")

    previous_known_replicas = state.last_known_replicas
    replicas = None
    if hasattr(scaler, "get_current_replicas_with_retry"):
        replicas = scaler.get_current_replicas_with_retry(max_retries=1)
        if not isinstance(replicas, (int, np.integer)) and hasattr(scaler, "get_current_replicas"):
            replicas = scaler.get_current_replicas()
    else:
        replicas = scaler.get_current_replicas()
    if replicas is not None:
        state.consecutive_k8s_failures = 0
        if replicas != previous_known_replicas and state.last_two_actions[1] is not None:
            logger.info(
                "Replica drift detected: expected %d, observed %d",
                previous_known_replicas,
                replicas,
            )
        state.last_known_replicas = replicas
    else:
        replicas = state.last_known_replicas
        state.consecutive_k8s_failures += 1
        logger.warning(
            "Failed to get replica count (attempt %d/%d), using last known: %d",
            state.consecutive_k8s_failures,
            cfg.controller.max_consecutive_failures,
            replicas,
        )

    state_vector = encode_state(
        metrics=metrics,
        current_replicas=replicas,
        max_replicas=cfg.env.max_replicas,
        request_rate_normalizer=cfg.controller.request_rate_normalizer,
        timezone_str=cfg.controller.time_feature_timezone,
    )

    valid, err = validate_state_vector(state_vector)
    if not valid:
        logger.error("Invalid state vector: %s | replicas=%d, cpu=%s", err, replicas,
                     f"{metrics.cpu_utilization if metrics else 'N/A'}")
        return False

    action_probs = agent.get_action_probs(state_vector)
    raw_action_idx = int(np.argmax(action_probs))
    raw_action_name = ACTION_NAMES[raw_action_idx]
    confidence = float(action_probs[raw_action_idx])

    final_action, suppressed, suppression_reason = apply_suppression(
        state, raw_action_idx, raw_action_name, confidence, cfg.controller
    )

    desired_replicas = compute_desired_replicas(
        final_action,
        replicas,
        cfg.env.min_replicas,
        cfg.env.max_replicas,
    )

    # Compute human-readable decision explanation
    cpu_val = metrics.cpu_utilization if metrics else 0.0
    if suppression_reason is not None:
        explanation = f"Suppressed: {suppression_reason} → MAINTAIN"
    elif final_action == "SCALE_UP":
        explanation = f"Increasing load (cpu={cpu_val:.2f}) → scaling up"
    elif final_action == "SCALE_DOWN":
        explanation = f"Low utilization (cpu={cpu_val:.2f}) → scaling down"
    else:
        explanation = f"Stable system (cpu={cpu_val:.2f}) → no scaling"

    decision = ScalingDecision(
        previous_replicas=replicas,
        new_replicas=desired_replicas,
        action=final_action,
        confidence_score=confidence,
        cpu_utilization=cpu_val,
        memory_utilization=metrics.memory_utilization if metrics else 0.0,
        request_rate=metrics.request_rate if metrics else 0.0,
        reason=explanation,
    )

    cooldown_remaining = get_cooldown_remaining(state, cfg.controller.cooldown_seconds)

    emit_decision(
        firebase, decision, suppressed, suppression_reason,
        cfg.controller.mode, state_vector, action_probs, cooldown_remaining,
    )
    emit_metrics(firebase, metrics, replicas)
    emit_health(firebase, cfg.controller, state, metrics, replicas)

    log_decision(
        raw_action_name, final_action, suppressed, suppression_reason,
        replicas, desired_replicas, confidence, metrics, explanation,
    )

    # Execute scaling based on mode
    if not suppressed and final_action != "MAINTAIN":
        if cfg.controller.mode == "dry-run":
            logger.info(
                "DRY-RUN: would scale from %d to %d replicas",
                replicas, desired_replicas,
            )
            scaler.scale(decision)
        elif cfg.controller.mode == "active":
            scaler.scale(decision)
        # shadow mode: never call scaler.scale()

    if not suppressed and final_action != "MAINTAIN":
        update_cooldown(state, current_time)

    if not suppressed:
        state.last_two_actions = [state.last_two_actions[1], raw_action_name]

    return True


def run_loop(agent, collector, scaler, firebase, cfg: Config):
    state = ControllerState()
    state.last_known_replicas = cfg.env.min_replicas

    def handle_signal(signum, frame):
        logger.info("Received signal %d, initiating graceful shutdown", signum)
        state.running = False

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    logger.info(
        "Controller starting | mode=%s | interval=%ds | cooldown=%ds | confidence=%.2f",
        cfg.controller.mode,
        cfg.controller.loop_interval_seconds,
        cfg.controller.cooldown_seconds,
        cfg.controller.policy_min_confidence,
    )

    firebase.update_health("starting", {
        "mode": cfg.controller.mode,
        "controller_version": cfg.controller.version,
        "checkpoint_loaded": cfg.controller.checkpoint_path,
        "loop_interval_seconds": cfg.controller.loop_interval_seconds,
        "cooldown_seconds": cfg.controller.cooldown_seconds,
    })

    iteration = 0
    while state.running:
        iteration += 1
        tick = time.time()

        success = run_iteration(agent, collector, scaler, firebase, state, cfg)

        elapsed = time.time() - tick
        sleep_time = max(0, cfg.controller.loop_interval_seconds - elapsed)
        if sleep_time > 0:
            time.sleep(sleep_time)

    logger.info("Controller shutdown complete")


def main():
    args = parse_args()
    cfg = build_config(args)
    init_logging(cfg.controller.log_level)

    agent = load_checkpoint(cfg.controller.checkpoint_path, cfg.agent)
    collector = init_collector(cfg)
    scaler = init_scaler(cfg)
    firebase = init_firebase(cfg)

    run_loop(agent, collector, scaler, firebase, cfg)


if __name__ == "__main__":
    main()
