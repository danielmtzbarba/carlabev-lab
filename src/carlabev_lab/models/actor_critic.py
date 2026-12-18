"""Actor-critic over a shared encoder. The model config travels with checkpoints."""

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.distributions import Categorical, Normal

from carlabev_lab.models.encoder import CnnEncoder, layer_init


class ActorCritic(nn.Module, ABC):
    def __init__(self, config: dict, outputs: int):
        super().__init__()
        self.config = config
        self.encoder = CnnEncoder(
            config["obs_shape"],
            config["channels"],
            config["features"],
            config["scale"],
        )
        self.critic = layer_init(nn.Linear(config["features"], 1), std=1)
        self.actor = layer_init(nn.Linear(config["features"], outputs), std=0.01)

    def value(self, obs):
        return self.critic(self.encoder(obs)).view(-1)

    @abstractmethod
    def act(self, obs, raw_action=None, deterministic=False):
        """Return (raw action, env action, log prob, entropy, value)."""


class DiscreteActorCritic(ActorCritic):
    def __init__(self, config):
        super().__init__(config, config["actions"])

    def act(self, obs, raw_action=None, deterministic=False):
        hidden = self.encoder(obs)
        dist = Categorical(logits=self.actor(hidden))
        if raw_action is None:
            raw_action = dist.probs.argmax(-1) if deterministic else dist.sample()
        value = self.critic(hidden).view(-1)
        return (
            raw_action,
            raw_action,
            dist.log_prob(raw_action),
            dist.entropy(),
            value,
        )


class SquashedGaussianActorCritic(ActorCritic):
    """Gas and brake in [0, 1], steering in [-1, 1]."""

    def __init__(self, config):
        super().__init__(config, 3)
        self.log_std = nn.Parameter(torch.zeros(1, 3))

    def act(self, obs, raw_action=None, deterministic=False):
        hidden = self.encoder(obs)
        mean = self.actor(hidden)
        dist = Normal(mean, self.log_std.expand_as(mean).exp())
        if raw_action is None:
            raw_action = mean if deterministic else dist.sample()
        gas, steer, brake = raw_action.unbind(-1)
        gas, steer, brake = gas.sigmoid(), steer.tanh(), brake.sigmoid()
        jacobian = torch.stack(
            [
                (gas + 1e-6).log() + (1 - gas + 1e-6).log(),
                (1 - steer**2 + 1e-6).log(),
                (brake + 1e-6).log() + (1 - brake + 1e-6).log(),
            ],
            dim=-1,
        )
        log_prob = (dist.log_prob(raw_action) - jacobian).sum(-1)
        action = torch.stack([gas, steer, brake], dim=-1)
        value = self.critic(hidden).view(-1)
        return raw_action, action, log_prob, dist.entropy().sum(-1), value


def build_actor_critic(config: dict) -> ActorCritic:
    kinds = {"discrete": DiscreteActorCritic, "continuous": SquashedGaussianActorCritic}
    return kinds[config["kind"]](config)


def model_config(
    observation_space, action_space, *, channels: list[int], features: int
) -> dict:
    discrete = hasattr(action_space, "n")
    return {
        "kind": "discrete" if discrete else "continuous",
        "actions": int(action_space.n) if discrete else 3,
        "obs_shape": tuple(observation_space.shape),
        "channels": list(channels),
        "features": features,
        # Images arrive in [0, 255], semantic masks in [0, 1].
        "scale": 1 / 255 if observation_space.high.max() > 1.5 else 1.0,
    }
