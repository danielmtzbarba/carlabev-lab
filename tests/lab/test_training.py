from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from carlabev_lab.algorithms.ppo import PPO
from carlabev_lab.config.loader import load_studies
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.tracking.sinks import CsvTable
from carlabev_lab.training.callbacks import save_checkpoint

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def short_spec():
    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    # A 2 s limit ends episodes often, so resets happen inside the test.
    env = spec.env.model_copy(update={"max_episode_duration_s": 2.0})
    return spec.model_copy(update={"env": env})


def build(spec):
    torch.manual_seed(0)
    envs = build_vector_env(spec.env, num_envs=2, seed=0)
    context = TrainContext(
        rng=np.random.default_rng(0),
        device="cpu",
        envs=envs,
        protocol=build_protocol(spec.train, seed=0, key="t", num_envs=2),
    )
    params = PPO.Params(
        total_timesteps=4 * 64, num_steps=32, channels=[8, 16, 16], fc_size=32
    )
    return PPO(params, context), envs


@pytest.mark.integration
@pytest.mark.envdep
def test_resumed_run_matches_an_uninterrupted_one(tmp_path):
    spec = short_spec()
    first, envs = build(spec)
    with closing(envs):
        for _ in range(2):
            first.step()
        save_checkpoint(first, tmp_path / "last.pt")
        for _ in range(2):
            first.step()
        expected = first.pop_episodes()

    second, envs = build(spec)
    with closing(envs):
        second.restore(torch.load(tmp_path / "last.pt", weights_only=False))
        for _ in range(2):
            second.step()
        resumed = second.pop_episodes()

    assert second.finished and first.finished
    assert resumed and resumed == [e for e in expected if e["step"] > 2 * 64]
    for a, b in zip(first.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.integration
@pytest.mark.envdep
def test_evaluation_does_not_depend_on_the_number_of_envs():
    """LAB-03: same scene multiset and identical records for 1, 3 and 7 envs.

    16 episodes, so every slot is refilled several times at 3 and 7 envs.
    14 envs is checked by `drl validate` on the cluster.
    """
    spec = short_spec()
    learner, envs = build(spec)
    envs.close()
    episodes = episode_list(spec.eval.protocols, count=16)

    def run(num_envs):
        with closing(
            build_vector_env(spec.env, num_envs=num_envs, seed=0, evaluation=True)
        ) as eval_envs:
            records = evaluate(
                learner.policy(),
                eval_envs,
                episodes,
                run_id="r",
                seed=0,
                checkpoint_step=0,
            )
            return sorted(records, key=lambda r: r.episode)

    one, three, seven = run(1), run(3), run(7)

    assert [r.episode for r in one] == list(range(16))
    scenes = sorted(r.scene_key for r in one)
    assert sorted(r.scene_key for r in three) == scenes
    assert sorted(r.scene_key for r in seven) == scenes
    assert one == three == seven
    assert all(r.scene_key and r.route_length_m > 0 for r in one)


@pytest.mark.unit
def test_csv_table_accepts_new_columns_and_truncates(tmp_path):
    table = CsvTable(tmp_path / "t.csv")
    table.append([{"step": 1, "a": 1}])
    table.append([{"step": 2, "a": 2, "b": 3}])
    table.append([{"step": 3, "a": 4}])

    table.truncate(2)

    assert [row["step"] for row in table.rows()] == ["1", "2"]
    assert table.rows()[1]["b"] == "3"
