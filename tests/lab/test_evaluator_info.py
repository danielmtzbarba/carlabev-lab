"""A policy gets, for every slot, the info that belongs to its observation."""

import random

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.evaluation import evaluator
from carlabev_lab.evaluation.episodes import Episode
from carlabev_lab.evaluation.evaluator import evaluate


class Labelled(gym.Env):
    """Shows (episode, t) in both the observation and the info."""

    observation_space = gym.spaces.Box(0, 100, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        per_slot = (options or {}).get("per_slot", [{}])
        self.options = per_slot[self.slot]
        self.episode, self.t = self.options["episode"], 0
        return self.observe()

    def observe(self):
        label = {"episode": self.episode, "t": self.t}
        if self.t % 2:
            label["only_on_odd_steps"] = f"{self.episode}:{self.t}"
        obs = np.array([self.episode, self.t], np.float32)
        return obs, {"label": label}

    def step(self, action):
        self.t += 1
        obs, info = self.observe()
        done = self.t >= self.options["length"]
        if done:
            info["episode_info"] = {"episode": self.episode}
        return obs, 0.0, done, False, info


def make(slot):
    env = Labelled()
    env.slot = slot
    return env


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["sync", "async"])
@pytest.mark.parametrize("num_envs", [1, 3, 4])
def test_info_belongs_to_the_observation_it_comes_with(monkeypatch, backend, num_envs):
    rng = random.Random(num_envs)
    episodes = [
        Episode(i, "s", i, {"episode": i, "length": rng.randint(1, 6)})
        for i in range(12)
    ]
    seen = []

    class Spy:
        policy_id, mode = "spy", "rule_based"

        def reset(self, mask):
            pass

        def act(self, obs, info):
            assert "label" in info, "no info with the first observation"
            label = info["label"]
            for slot, (episode, t) in enumerate(obs.astype(int)):
                assert (label["episode"][slot], label["t"][slot]) == (episode, t)
                odd = label.get("_only_on_odd_steps", np.zeros(num_envs, bool))
                assert bool(odd[slot]) == bool(t % 2), "a key of another step"
                # An ended episode's summary must not reach the next one.
                ended = info.get("_episode_info", np.zeros(num_envs, bool))
                assert not ended[slot]
                seen.append((episode, t))
            return np.zeros(num_envs, np.int64)

    monkeypatch.setattr(evaluator, "episode_record", lambda info, **who: who["episode"])
    factories = [lambda slot=slot: make(slot) for slot in range(num_envs)]
    options = {"autoreset_mode": gym.vector.AutoresetMode.DISABLED}
    if backend == "sync":
        envs = gym.vector.SyncVectorEnv(factories, **options)
    else:
        envs = gym.vector.AsyncVectorEnv(factories, context="spawn", **options)
    try:
        records = list(
            evaluate(Spy(), envs, episodes, run_id="r", seed=0, checkpoint_step=0)
        )
    finally:
        envs.close()
    assert sorted(records) == list(range(12))
    assert {(e.index, 0) for e in episodes} <= set(seen)
