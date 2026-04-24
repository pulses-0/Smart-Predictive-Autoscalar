"""
Tests for the metrics collector module.
"""
from rl_agent.metrics_collector import (
    PrometheusCollector,
    SyntheticCollector,
    create_collector,
)


class TestSyntheticCollector:
    """Tests for synthetic metrics generation."""

    def test_collect_returns_bounded_metrics(self):
        collector = SyntheticCollector(seed=7)
        metrics = collector.collect()

        assert 0.0 <= metrics.cpu_utilization <= 1.0
        assert 0.0 <= metrics.memory_utilization <= 1.0
        assert metrics.request_rate > 0.0
        assert metrics.timestamp > 0.0

    def test_consecutive_samples_advance(self):
        collector = SyntheticCollector(seed=7)
        first = collector.collect()
        second = collector.collect()

        assert first.to_dict() != second.to_dict()


class TestCollectorFactory:
    """Tests for the collector factory helper."""

    def test_create_collector_simulation(self):
        collector = create_collector(simulate=True)
        assert isinstance(collector, SyntheticCollector)

    def test_create_collector_prometheus(self):
        collector = create_collector(
            prometheus_url="http://localhost:9090",
            simulate=False,
        )
        assert isinstance(collector, PrometheusCollector)
