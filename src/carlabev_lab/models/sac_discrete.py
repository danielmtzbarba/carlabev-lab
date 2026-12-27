"""Networks of SAC-Discrete: a categorical actor and twin critics that value
every action at once, on one shared encoder. The config travels with
checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

from carlabev_lab.models.encoder import CnnEncoder, layer_init


class DiscreteCritic(nn.Module):
    """``Q(s, .)``: one value per action from encoder features."""

    def __init__(self, features: int, actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(features, hidden)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden, actions), std=1),
        )

    def forward(self, features):
        return self.net(features)


class SACDiscreteNetwork(nn.Module):
    """Encoder, categorical actor and two critics. The critics' loss trains the
    encoder; the actor is given detached features."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        features, actions = config["features"], config["actions"]
        self.encoder = CnnEncoder(
            config["obs_shape"], config["channels"], features, config["scale"]
        )
        self.actor = layer_init(nn.Linear(features, actions), std=0.01)
        self.q1 = DiscreteCritic(features, actions, config["hidden"])
        self.q2 = DiscreteCritic(features, actions, config["hidden"])

    def critics(self) -> list[nn.Parameter]:
        """Parameters trained by the critic loss: encoder and both critics."""
        return [
            *self.encoder.parameters(),
            *self.q1.parameters(),
            *self.q2.parameters(),
        ]

    def policy(self, features) -> tuple[torch.Tensor, torch.Tensor]:
        """Action probabilities and their logarithms, ``(B, actions)`` each."""
        logits = self.actor(features)
        return F.softmax(logits, dim=-1), F.log_softmax(logits, dim=-1)

    def min_q(self, features) -> torch.Tensor:
        return torch.min(self.q1(features), self.q2(features))


def sac_discrete_config(
    observation_space,
    action_space,
    *,
    channels: list[int],
    features: int,
    hidden: int = 256,
) -> dict:
    if not hasattr(action_space, "n"):
        raise ValueError(
            "SAC-Discrete needs a discrete action space; got "
            f"{type(action_space).__name__} (use sac for continuous actions)"
        )
    return {
        "kind": "sac_discrete",
        "actions": int(action_space.n),
        "obs_shape": tuple(observation_space.shape),
        "channels": list(channels),
        "features": features,
        "hidden": hidden,
        # Images arrive in [0, 255], semantic masks in [0, 1].
        "scale": 1 / 255 if observation_space.high.max() > 1.5 else 1.0,
    }
