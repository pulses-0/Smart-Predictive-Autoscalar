"""
Smoke tests for the demo runner.
"""
import json

from rl_agent.agent import PPOAgent
import run_demo as demo_module


class TestRunDemo:
    """Tests for the local demo workflow."""

    def test_run_demo_writes_dashboard_state(self, monkeypatch, tmp_path):
        output_dir = tmp_path / "public"
        output_file = output_dir / "demo-data.json"

        monkeypatch.setattr(demo_module, "DEMO_DATA_DIR", output_dir)
        monkeypatch.setattr(demo_module, "DEMO_DATA_FILE", output_file)
        monkeypatch.setattr(demo_module, "demo_state", demo_module.DemoState())

        agent = demo_module.run_demo(
            episodes=1,
            max_steps=2,
            sleep_seconds=0,
        )

        assert isinstance(agent, PPOAgent)
        assert output_file.exists()

        payload = json.loads(output_file.read_text())
        assert payload["agent_status"] == "trained"
        assert payload["current_episode"] == 1
        assert payload["total_episodes"] == 1
        assert payload["decisions"]
