"""Actor-critic over a shared encoder. The model config travels with checkpoints."""

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.distributions import Beta, Categorical, Normal
from torch.nn import functional as F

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


class BetaActorCritic(ActorCritic):
    """A Beta distribution per action dimension, scaled onto the action bounds.

    alpha, beta = softplus(.) + 1 keeps the density unimodal; the deterministic
    action is the mode. Log-probabilities and entropy are those of the action
    in its bounds (the change of variables adds a constant per dimension).
    """

    EPS = 1e-6

    def __init__(self, config):
        super().__init__(config, 2 * config["actions"])
        low = torch.as_tensor(config["low"], dtype=torch.float32)
        high = torch.as_tensor(config["high"], dtype=torch.float32)
        self.register_buffer("low", low)
        self.register_buffer("span", high - low)

    def distribution(self, hidden) -> Beta:
        alpha, beta = (F.softplus(self.actor(hidden)) + 1.0).chunk(2, dim=-1)
        return Beta(alpha, beta)

    @staticmethod
    def mode(dist: Beta) -> torch.Tensor:
        alpha, beta = dist.concentration1, dist.concentration0
        denominator = alpha + beta - 2.0
        # alpha = beta = 1 is uniform; its mean is a well-defined choice.
        return torch.where(
            denominator > 1e-6,
            (alpha - 1.0) / denominator.clamp_min(1e-6),
            torch.full_like(alpha, 0.5),
        )

    def act(self, obs, raw_action=None, deterministic=False):
        hidden = self.encoder(obs)
        dist = self.distribution(hidden)
        if raw_action is None:
            raw_action = self.mode(dist) if deterministic else dist.sample()
        unit = raw_action.clamp(self.EPS, 1.0 - self.EPS)
        scale = self.span.log().sum()
        log_prob = dist.log_prob(unit).sum(-1) - scale
        entropy = dist.entropy().sum(-1) + scale
        action = self.low + self.span * raw_action
        value = self.critic(hidden).view(-1)
        return raw_action, action, log_prob, entropy, value


HEADS = {
    "discrete": DiscreteActorCritic,
    "squashed_gaussian": SquashedGaussianActorCritic,
    "beta": BetaActorCritic,
    # Name used by checkpoints written before the Beta head existed.
    "continuous": SquashedGaussianActorCritic,
}
GSB_BOUNDS = ((0.0, -1.0, 0.0), (1.0, 1.0, 1.0))


def build_actor_critic(config: dict) -> ActorCritic:
    return HEADS[config["kind"]](config)


def model_config(
    observation_space,
    action_space,
    *,
    channels: list[int],
    features: int,
    continuous_head: str = "squashed_gaussian",
) -> dict:
    discrete = hasattr(action_space, "n")
    if discrete:
        if continuous_head != "squashed_gaussian":
            raise ValueError(
                f"continuous_head={continuous_head!r} needs a continuous action space"
            )
        bounds = {}
    else:
        low, high = action_space.low.tolist(), action_space.high.tolist()
        if (
            continuous_head == "squashed_gaussian"
            and (tuple(low), tuple(high)) != GSB_BOUNDS
        ):
            raise ValueError(
                "The squashed Gaussian head is for (gas, steer, brake) actions; "
                f"got bounds {low} to {high}"
            )
        bounds = {"low": low, "high": high}
    return {
        "kind": "discrete" if discrete else continuous_head,
        "actions": int(action_space.n) if discrete else int(action_space.shape[0]),
        **bounds,
        "obs_shape": tuple(observation_space.shape),
        "channels": list(channels),
        "features": features,
        # Images arrive in [0, 255], semantic masks in [0, 1].
        "scale": 1 / 255 if observation_space.high.max() > 1.5 else 1.0,
    }
