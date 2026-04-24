"""
Prometheus Metrics Collector with synthetic fallback.

Fetches CPU utilization, memory utilization, and request rate
from a Prometheus server. Falls back to realistic synthetic data
generation for development/testing.
"""
import math
import time
import random
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MetricsSnapshot:
    """A single observation of cluster metrics."""
    cpu_utilization: float      # 0.0 – 1.0
    memory_utilization: float   # 0.0 – 1.0
    request_rate: float         # requests per second
    timestamp: float            # epoch seconds

    def to_dict(self) -> dict:
        return {
            "cpu_utilization": round(self.cpu_utilization, 4),
            "memory_utilization": round(self.memory_utilization, 4),
            "request_rate": round(self.request_rate, 2),
            "timestamp": self.timestamp,
        }


class PrometheusCollector:
    """Fetch real metrics from a Prometheus endpoint."""

    def __init__(
        self,
        prometheus_url: str,
        cpu_query: str = '1 - avg(rate(node_cpu_seconds_total{mode="idle"}[2m]))',
        mem_query: str = '1 - (node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)',
        rps_query: str = 'sum(rate(http_requests_total[1m]))',
    ):
        self.url = prometheus_url.rstrip("/")
        self.cpu_query = cpu_query
        self.mem_query = mem_query
        self.rps_query = rps_query

    def query(self, promql: str, timeout: float = 5.0) -> Optional[float]:
        try:
            import requests
            resp = requests.get(
                f"{self.url}/api/v1/query",
                params={"query": promql},
                timeout=timeout,
            )
            data = resp.json()
            if data["status"] == "success" and data["data"]["result"]:
                return float(data["data"]["result"][0]["value"][1])
        except Exception as e:
            logger.warning("Prometheus query failed: %s", e)
        return None

    def collect(self) -> Optional[MetricsSnapshot]:
        return self._collect_impl(max_retries=0)

    def collect_with_freshness(
        self, max_age_seconds: float = 30.0, retry_count: int = 1
    ) -> tuple[Optional[MetricsSnapshot], bool]:
        """
        Collect metrics with freshness validation.

        Args:
            max_age_seconds: Maximum acceptable age of metrics in seconds.
            retry_count: Number of retries on failure.

        Returns:
            (metrics, is_fresh) tuple. is_fresh is True if metrics were
            successfully collected within the freshness window.
        """
        snapshot = self._collect_impl(retry_count)
        if snapshot is None:
            return None, False
        age = time.time() - snapshot.timestamp
        if age > max_age_seconds:
            logger.warning(
                "Metrics are stale: age=%.1fs > max_age=%.1fs",
                age,
                max_age_seconds,
            )
            return snapshot, False
        return snapshot, True

    def _collect_impl(self, max_retries: int = 0) -> Optional[MetricsSnapshot]:
        cpu = self.query(self.cpu_query)
        mem = self.query(self.mem_query)
        rps = self.query(self.rps_query)

        if cpu is not None and mem is not None and rps is not None:
            return MetricsSnapshot(
                cpu_utilization=cpu,
                memory_utilization=mem,
                request_rate=rps,
                timestamp=time.time(),
            )

        for attempt in range(max_retries):
            time.sleep(1.0)
            cpu = self.query(self.cpu_query) if cpu is None else cpu
            mem = self.query(self.mem_query) if mem is None else mem
            rps = self.query(self.rps_query) if rps is None else rps
            if cpu is not None and mem is not None and rps is not None:
                return MetricsSnapshot(
                    cpu_utilization=cpu,
                    memory_utilization=mem,
                    request_rate=rps,
                    timestamp=time.time(),
                )
        return None


class SyntheticCollector:
    """
    Generate realistic synthetic metrics for development.

    Simulates a diurnal traffic pattern with random spikes,
    correlated CPU/memory usage, and noise.
    """

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._spike_active = False
        self._spike_remaining = 0

    def collect(self) -> MetricsSnapshot:
        hour = (self._step * 0.25) % 24  # each step ≈ 15-min
        # Diurnal pattern: peak at 14:00, trough at 04:00
        base_load = 0.3 + 0.35 * math.sin(math.pi * (hour - 4) / 12)
        base_load = max(0.05, min(base_load, 0.95))

        # Random traffic spikes
        if not self._spike_active and self._rng.random() < 0.08:
            self._spike_active = True
            self._spike_remaining = self._rng.integers(2, 8)
        if self._spike_active:
            base_load = min(base_load + self._rng.uniform(0.15, 0.4), 0.98)
            self._spike_remaining -= 1
            if self._spike_remaining <= 0:
                self._spike_active = False

        noise = self._rng.normal(0, 0.03)
        cpu = np.clip(base_load + noise, 0.01, 0.99)
        mem = np.clip(cpu * self._rng.uniform(0.7, 1.1) + self._rng.normal(0, 0.02), 0.01, 0.99)
        rps = max(1.0, base_load * 1000 + self._rng.normal(0, 30))

        self._step += 1
        return MetricsSnapshot(
            cpu_utilization=float(cpu),
            memory_utilization=float(mem),
            request_rate=float(rps),
            timestamp=time.time(),
        )

    def collect_with_freshness(
        self, max_age_seconds: float = 30.0, retry_count: int = 1
    ) -> tuple[Optional[MetricsSnapshot], bool]:
        """Synthetic metrics are always fresh."""
        return self.collect(), True


def create_collector(prometheus_url: str = "", simulate: bool = True):
    """Factory: return the appropriate metrics collector."""
    if simulate:
        logger.info("Using SYNTHETIC metrics collector")
        return SyntheticCollector()
    if not prometheus_url:
        raise ValueError("prometheus_url is required when simulate=False")
    logger.info("Using PROMETHEUS collector at %s", prometheus_url)
    return PrometheusCollector(prometheus_url)
