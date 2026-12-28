"""Behaviour cloning on synthetic demonstrations."""

import copy

import gymnasium as gym
import numpy as np
import pytest
import torch
from pydantic import ValidationError

from carlabev_lab.algorithms import ALGORITHMS, bc, ppo
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.core.frames import FrameCodec
from carlabev_lab.models.actor_critic import build_actor_critic, model_config
from carlabev_lab.policies.checkpoint import load_policy
from carlabev_lab.tracking.seeding import seed_everything
from carlabev_lab.training.callbacks import Checkpoint
from carlabev_lab.training.runner import train

pytestmark = pytest.mark.unit
SMALL = dict(channels=[8, 16, 16], fc_size=64)
SHAPE = (4, 36, 36)


class Demos:
    """``n`` random observations with random labels: only memorising fits them."""

    def __init__(self, n=256, seed=0, fingerprint="demos", space=None):
        rng = np.random.default_rng(seed)
        self.obs = rng.integers(0, 2, (n, *SHAPE)).astype(np.uint8)
        self.observation_space = gym.spaces.Box(0.0, 1.0, SHAPE, np.float32)
        self.action_space = space or gym.spaces.Discrete(30)
        self.expert_actions = rng.integers(0, 30, n)
        self.fingerprint = fingerprint
        codec = FrameCodec(self.observation_space, 2)
        self.encoding, self.obs_shape = codec.encoding, codec.obs_shape
        self.frame_size = codec.frame_size
        stacks = self.obs.reshape(n, 2, -1)
        self.encoded = np.packbits(stacks.astype(bool), axis=-1)

    def sample(self, batch_size, rng, *, packed=False):
        rows = rng.integers(0, len(self.obs), batch_size)
        obs = self.encoded if packed else self.obs
        return {"obs": obs[rows], "expert_action": self.expert_actions[rows]}


def learner(seed=0, data=None, **params):
    rng = seed_everything(seed, deterministic=False)
    options = {"total_timesteps": 20, "batch_size": 32, "steps_per_iteration": 5}
    options |= SMALL | params
    context = TrainContext(rng, "cpu", dataset=data if data is not None else Demos())
    return bc.BC(bc.Params(**options), context)


def weights(algorithm):
    return {k: v.clone() for k, v in algorithm.model.state_dict().items()}


def equal(left, right):
    return all(torch.equal(left[name], right[name]) for name in left)


def test_256_transitions_are_learned_to_99_percent():
    data = Demos(256)
    cloned = learner(data=data, total_timesteps=400, batch_size=256, learning_rate=1e-3)
    train(cloned)
    played = cloned.policy().act(data.obs, {})
    assert (played == data.expert_actions).mean() >= 0.99
    majority = np.bincount(data.expert_actions).max() / 256
    assert cloned.majority_accuracy == majority < 0.2


def test_the_loss_is_the_cross_entropy_of_the_expert_s_actions():
    cloned = learner(steps_per_iteration=1)
    before, state = copy.deepcopy(cloned.model), cloned.rng.bit_generator.state
    metrics = cloned.step()
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    drawn = cloned.data.sample(32, rng)
    obs = torch.as_tensor(drawn["obs"])
    actions = torch.as_tensor(drawn["expert_action"])
    _, _, log_prob, _, _ = before.act(obs, actions)
    assert metrics["loss/cross_entropy"] == pytest.approx(
        -log_prob.mean().item(), rel=1e-5
    )


def test_the_same_seed_and_dataset_give_identical_weights():
    first = learner(3)
    train(first)
    trained = weights(first)
    second = learner(3)
    train(second)
    assert equal(trained, weights(second))
    other = learner(4)
    train(other)
    assert not equal(trained, weights(other))


def test_a_resumed_learner_matches_an_uninterrupted_one(tmp_path):
    whole = learner(1)
    train(whole)

    part = learner(1)
    part.step()
    part.step()
    torch.save(part.snapshot(), tmp_path / "last.pt")
    resumed = learner(999)  # its own seed must not matter
    resumed.restore(torch.load(tmp_path / "last.pt", weights_only=False))
    assert resumed.global_step == 10
    train(resumed)
    assert equal(weights(whole), weights(resumed))


def test_resuming_on_other_demonstrations_is_refused():
    state = learner().snapshot()
    other = learner(data=Demos(fingerprint="another recording"))
    with pytest.raises(ValueError, match="other demonstrations"):
        other.restore(state)


def test_only_the_encoder_and_the_actor_learn():
    cloned = learner()
    initial = weights(cloned)
    train(cloned)
    for name, value in weights(cloned).items():
        assert torch.equal(value, initial[name]) is name.startswith("critic"), name


def test_the_network_is_ppo_s():
    data = Demos()
    cloned, defaults = learner(data=data), ppo.Params()
    assert bc.Params(total_timesteps=1).channels == defaults.channels
    assert bc.Params(total_timesteps=1).fc_size == defaults.fc_size
    config = model_config(
        data.observation_space,
        data.action_space,
        channels=SMALL["channels"],
        features=SMALL["fc_size"],
    )
    assert cloned.model.config == config
    # Built from the same seed, it starts where PPO would.
    seed_everything(0, deterministic=False)
    assert equal(weights(cloned), build_actor_critic(config).state_dict())


def test_a_checkpoint_loads_as_a_ppo_checkpoint(tmp_path):
    data = Demos()
    cloned = learner(data=data)
    train(cloned, [Checkpoint(tmp_path, 1000)])
    policy, step = load_policy(tmp_path / "final.pt", device="cpu")
    assert (step, policy.mode) == (20, "deterministic")
    np.testing.assert_array_equal(
        policy.act(data.obs, {}), cloned.policy().act(data.obs, {})
    )
    # PPO's own loading code, critic included.
    state = torch.load(tmp_path / "final.pt", weights_only=False)
    build_actor_critic(state["model_config"]).load_state_dict(state["model"])


def test_batches_decoded_on_the_device_train_identically():
    plain = learner(2)
    train(plain)
    encoded = learner(2)
    encoded.packed = True  # what an accelerator does
    train(encoded)
    assert equal(weights(plain), weights(encoded))


def test_the_budget_is_exact_and_has_no_default():
    cloned = learner(total_timesteps=7, steps_per_iteration=3)
    seen = []
    while not cloned.finished:
        assert cloned.step()["speed/steps_per_second"] > 0
        seen.append(cloned.global_step)
    assert seen == [3, 6, 7]
    assert bc.BC.budget_unit(cloned.params, 14) == 1
    assert cloned.pop_episodes() == []
    with pytest.raises(ValidationError, match="total_timesteps"):
        bc.Params()


def test_what_it_cannot_learn_from_is_refused():
    params = bc.Params(total_timesteps=1, **SMALL)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="needs a dataset"):
        bc.BC(params, TrainContext(rng, "cpu"))
    continuous = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    with pytest.raises(ValueError, match="discrete actions"):
        learner(data=Demos(space=continuous))
    with pytest.raises(ValueError, match="not actions of"):
        learner(data=Demos(space=gym.spaces.Discrete(5)))


def test_it_is_registered_for_discrete_action_spaces():
    assert ALGORITHMS.get("bc") is bc.BC
    assert bc.BC.action_spaces == ("discrete",)
