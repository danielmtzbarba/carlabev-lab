"""The evaluator's observer sees each listed decision once, and nothing else."""

from collections import Counter

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.evaluation import evaluator
from carlabev_lab.evaluation.episodes import Episode, episode_list
from carlabev_lab.evaluation.evaluator import evaluate

pytestmark = pytest.mark.unit
LENGTHS = (5, 1, 3, 7, 2)


class Counting(gym.Env):
    """Observes (episode, step)."""

    observation_space = gym.spaces.Box(0, 100, (2,), np.float32)
    action_space = gym.spaces.Discrete(100)

    def __init__(self, slot):
        self.slot = slot

    def reset(self, *, seed=None, options=None):
        self.options = options["per_slot"][self.slot]
        self.t = 0
        return self.observe(), {}

    def observe(self):
        return np.array([self.options["episode"], self.t], np.float32)

    def step(self, action):
        self.t += 1
        done = self.t >= LENGTHS[self.options["episode"]]
        info = {"episode_info": {"episode": self.options["episode"]}} if done else {}
        return self.observe(), 0.0, done, False, info


class PlaysTheStep:
    policy_id, mode = "step", "rule_based"

    def reset(self, mask):
        pass

    def act(self, obs, info):
        return obs[:, 1].astype(np.int64)


@pytest.mark.parametrize("num_envs", [1, 2, 4])
def test_every_decision_once_and_no_idle_slot(monkeypatch, num_envs):
    monkeypatch.setattr(evaluator, "episode_record", lambda info, **who: who["episode"])
    envs = gym.vector.SyncVectorEnv(
        [lambda slot=slot: Counting(slot) for slot in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
    episodes = [Episode(i, "s", i, {"episode": i}) for i in range(len(LENGTHS))]
    seen, ended = [], set()

    def observer(playing, obs, info, actions):
        for slot, episode in enumerate(playing):
            if episode is None:
                continue
            assert episode.index not in ended, "observed after its record"
            assert obs[slot, 0] == episode.index
            assert actions[slot] == obs[slot, 1]
            seen.append((episode.index, int(obs[slot, 1])))

    played = evaluate(
        PlaysTheStep(),
        envs,
        episodes,
        run_id="r",
        seed=0,
        checkpoint_step=0,
        observer=observer,
    )
    for index in played:
        ended.add(index)
        assert sum(i == index for i, _ in seen) == LENGTHS[index]
    envs.close()
    expected = [(i, t) for i, n in enumerate(LENGTHS) for t in range(n)]
    assert Counter(seen) == Counter(expected)


def test_an_episode_list_s_seed_comes_from_the_namespace_it_names():
    protocol = ProtocolRef(name="random_navigation", params={"difficulty": "easy"})
    recorded = episode_list([protocol], count=3, seed=0, namespace="train")
    evaluated = episode_list([protocol], count=3)
    assert {e.seed for e in recorded}.isdisjoint(e.seed for e in evaluated)
    assert evaluated == episode_list([protocol], count=3, seed=20_000)
    with pytest.raises(ValueError):
        episode_list([protocol], count=3, seed=0)
    with pytest.raises(ValueError):
        episode_list([protocol], count=3, seed=10_000, namespace="train")
