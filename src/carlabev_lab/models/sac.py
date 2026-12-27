"""Networks of continuous SAC: a squashed-Gaussian actor and twin critics on
one shared encoder. The config travels with checkpoints."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from carlabev_lab.models.encoder import CnnEncoder, layer_init

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def tanh_log_det(u: torch.Tensor) -> torch.Tensor:
    """``log(1 - tanh(u)^2)``, in a form that stays finite for large ``|u|``."""
    return 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))


class SquashedGaussianActor(nn.Module):
    """``a = low + (tanh(u) + 1) / 2 * (high - low)`` with ``u ~ N(mean, std)``.

    Log-probabilities are those of ``a`` in its bounds: the Gaussian density
    minus the log-Jacobians of the tanh and of the affine map.
    """

    def __init__(self, features: int, low, high):
        super().__init__()
        low = torch.as_tensor(low, dtype=torch.float32)
        high = torch.as_tensor(high, dtype=torch.float32)
        self.register_buffer("centre", (high + low) / 2)
        self.register_buffer("half_span", (high - low) / 2)
        self.head = layer_init(nn.Linear(features, 2 * len(low)), std=0.01)

    def forward(self, features):
        mean, log_std = self.head(features).chunk(2, dim=-1)
        return mean, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def squash(self, u: torch.Tensor) -> torch.Tensor:
        return self.centre + self.half_span * torch.tanh(u)

    def log_prob(self, u, mean, log_std) -> torch.Tensor:
        gaussian = torch.distributions.Normal(mean, log_std.exp()).log_prob(u)
        return (gaussian - tanh_log_det(u) - self.half_span.log()).sum(-1)

    def sample(self, features, deterministic: bool = False):
        """Actions in the bounds and their log-probabilities (reparameterised)."""
        mean, log_std = self(features)
        if deterministic:
            u = mean
        else:
            u = mean + log_std.exp() * torch.randn_like(mean)
        return self.squash(u), self.log_prob(u, mean, log_std)


class Critic(nn.Module):
    """``Q(s, a)`` from encoder features and the action."""

    def __init__(self, features: int, actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(features + actions, hidden)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden, 1), std=1),
        )

    def forward(self, features, action):
        return self.net(torch.cat([features, action], dim=-1)).view(-1)


class SACNetwork(nn.Module):
    """Encoder, actor and two critics. The critics' loss trains the encoder;
    the actor is given detached features."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        features = config["features"]
        self.encoder = CnnEncoder(
            config["obs_shape"], config["channels"], features, config["scale"]
        )
        self.actor = SquashedGaussianActor(features, config["low"], config["high"])
        self.q1 = Critic(features, config["actions"], config["hidden"])
        self.q2 = Critic(features, config["actions"], config["hidden"])

    def critics(self) -> list[nn.Parameter]:
        """Parameters trained by the critic loss: encoder and both critics."""
        return [
            *self.encoder.parameters(),
            *self.q1.parameters(),
            *self.q2.parameters(),
        ]

    def min_q(self, features, action) -> torch.Tensor:
        return torch.min(self.q1(features, action), self.q2(features, action))


def sac_config(
    observation_space,
    action_space,
    *,
    channels: list[int],
    features: int,
    hidden: int = 256,
) -> dict:
    if hasattr(action_space, "n") or not hasattr(action_space, "low"):
        raise ValueError(
            "Continuous SAC needs a bounded continuous action space; got "
            f"{type(action_space).__name__} (use sac_discrete for discrete actions)"
        )
    return {
        "kind": "sac",
        "actions": int(action_space.shape[0]),
        "low": action_space.low.tolist(),
        "high": action_space.high.tolist(),
        "obs_shape": tuple(observation_space.shape),
        "channels": list(channels),
        "features": features,
        "hidden": hidden,
        # Images arrive in [0, 255], semantic masks in [0, 1].
        "scale": 1 / 255 if observation_space.high.max() > 1.5 else 1.0,
    }
