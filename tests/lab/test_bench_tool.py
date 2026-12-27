import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def tool():
    path = ROOT / "tools" / "bench_off_policy.py"
    spec = importlib.util.spec_from_file_location("bench_off_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_the_off_policy_benchmark_reports_every_learner_and_projects_hours(tmp_path):
    out = tmp_path / "bench.json"
    report = tool().main(
        ["--device", "cpu", "--obs", "8", "36", "36", "--frame-stack", "2"]
        + ["--num-envs", "2", "--rows", "20", "--repeats", "1", "--warmup", "0"]
        + [
            "--set",
            "batch_size=4",
            "--set",
            "channels=[4, 8, 8]",
            "--set",
            "fc_size=16",
        ]
        + ["--env-step-ms", "10", "--total-timesteps", "7200", "--out", str(out)]
    )
    assert json.loads(out.read_text()) == report
    assert set(report["learners"]) == {"dqn", "sac", "sac_discrete"}
    for result in report["learners"].values():
        assert all(
            result[k] > 0 for k in ("sample_ms", "update_ms", "act_ms", "insert_ms")
        )
        assert result["batch_size"] == 4
        # 2 envs, one update per 4 environment steps: half an update per vector step.
        assert result["updates_per_vector_step"] == 0.5
        per_step = (
            result["insert_ms"]
            + result["act_ms"]
            + 0.5 * (result["sample_ms"] + result["update_ms"])
        )
        assert result["learner_ms_per_vector_step"] == pytest.approx(per_step)
        assert result["hours_per_run"] == pytest.approx(3600 * (per_step + 10) / 3.6e6)
        assert result["env_steps_per_second"] == pytest.approx(2e3 / (per_step + 10))
