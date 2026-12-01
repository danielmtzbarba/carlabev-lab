from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from src.eval.eval_ppo import _aggregate_protocol_results, _evenly_spaced_indices, evaluate_ppo


@pytest.mark.unit
def test_evenly_spaced_indices_handles_small_counts():
    assert _evenly_spaced_indices(5, 0) == []
    assert _evenly_spaced_indices(5, 1) == [0]
    assert _evenly_spaced_indices(3, 10) == [0, 1, 2]


@pytest.mark.unit
def test_aggregate_protocol_results_weights_by_episode_count():
    protocol_results = {
        "a": {
            "episodes": 1,
            "mean_return": 10.0,
            "std_return": 1.0,
            "mean_length": 2.0,
            "success_rate": 1.0,
            "collision_rate": 0.0,
            "unfinished_rate": 0.0,
            "straight_fraction": 0.6,
            "left_turn_fraction": 0.1,
            "right_turn_fraction": 0.3,
            "mean_abs_accel_long": 0.1,
            "mean_abs_accel_lat": 0.1,
            "mean_abs_jerk_long": 0.1,
            "mean_abs_jerk_lat": 0.1,
            "mean_abs_yaw_rate": 0.1,
            "mean_abs_yaw_acc": 0.1,
            "comfort_violation_rate": 0.0,
            "harsh_brake_rate": 0.0,
        },
        "b": {
            "episodes": 3,
            "mean_return": 4.0,
            "std_return": 2.0,
            "mean_length": 6.0,
            "success_rate": 0.0,
            "collision_rate": 0.5,
            "unfinished_rate": 0.5,
            "straight_fraction": 0.2,
            "left_turn_fraction": 0.6,
            "right_turn_fraction": 0.2,
            "mean_abs_accel_long": 0.3,
            "mean_abs_accel_lat": 0.3,
            "mean_abs_jerk_long": 0.3,
            "mean_abs_jerk_lat": 0.3,
            "mean_abs_yaw_rate": 0.3,
            "mean_abs_yaw_acc": 0.3,
            "comfort_violation_rate": 0.5,
            "harsh_brake_rate": 0.25,
        },
    }

    aggregate = _aggregate_protocol_results(protocol_results)

    assert aggregate["mean_return"] == pytest.approx(5.5)
    assert aggregate["success_rate"] == pytest.approx(0.25)
    assert aggregate["straight_fraction"] == pytest.approx(0.3)
    assert aggregate["evaluated_protocol_ids"] == ["a", "b"]


@pytest.mark.integration
def test_evaluate_ppo_runs_with_fake_dependencies(
    monkeypatch, tiny_cfg, discrete_env, tmp_workdir, protocol_sampler
):
    import src.eval.eval_ppo as eval_mod

    class DummyAgent:
        is_continuous = False

        def load_state_dict(self, _state):
            return None

        def eval(self):
            return None

        def get_action_and_value(self, obs):
            batch = obs.shape[0]
            return (
                torch.zeros((batch,), dtype=torch.int64),
                torch.zeros((batch,), dtype=torch.float32),
                torch.zeros((batch,), dtype=torch.float32),
                torch.zeros((batch, 1), dtype=torch.float32),
            )

    simulator_config = object()

    def make_fake_env(run_config, *, eval):
        assert run_config is simulator_config
        assert eval is True
        return discrete_env

    monkeypatch.setattr(eval_mod, "to_carlabev_run_config", lambda _cfg: simulator_config)
    monkeypatch.setattr(eval_mod, "make_env", make_fake_env)
    monkeypatch.setattr(eval_mod, "build_agent", lambda *_args, **_kwargs: SimpleNamespace(agent=DummyAgent()))
    monkeypatch.setattr(
        eval_mod,
        "build_eval_protocol_samplers",
        lambda *_args, **_kwargs: {"random_nav_eval": protocol_sampler},
    )
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {})

    cfg = deepcopy(tiny_cfg)
    cfg.run_dir = str(tmp_workdir / "runs" / "eval-smoke")

    payload = evaluate_ppo(
        cfg=cfg,
        model_path="unused.pt",
        num_episodes=3,
        num_envs=discrete_env.num_envs,
        device="cpu",
        save_payload=False,
    )

    assert payload["aggregate"]["success_rate"] == pytest.approx(1.0)
    assert payload["protocols"]["random_nav_eval"]["episodes"] == 3
    assert discrete_env.reset_calls == [
        ([100, 101], [True, True]),
        ([200, 201], [True, True]),
    ]
