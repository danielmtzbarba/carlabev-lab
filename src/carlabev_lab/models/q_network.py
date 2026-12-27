"""Action values over a discrete action set. The config travels with checkpoints."""

from torch import nn

from carlabev_lab.models.encoder import CnnEncoder, layer_init


class QNetwork(nn.Module):
    """The shared CNN encoder and a linear head with one value per action."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.encoder = CnnEncoder(
            config["obs_shape"],
            config["channels"],
            config["features"],
            config["scale"],
        )
        self.head = layer_init(nn.Linear(config["features"], config["actions"]), std=1)

    def forward(self, obs):
        return self.head(self.encoder(obs))


def q_network_config(
    observation_space, action_space, *, channels: list[int], features: int
) -> dict:
    if not hasattr(action_space, "n"):
        raise ValueError(
            "Action values need a discrete action space; "
            f"got {type(action_space).__name__} {getattr(action_space, 'shape', '')}"
        )
    return {
        "kind": "q",
        "actions": int(action_space.n),
        "obs_shape": tuple(observation_space.shape),
        "channels": list(channels),
        "features": features,
        # Images arrive in [0, 255], semantic masks in [0, 1].
        "scale": 1 / 255 if observation_space.high.max() > 1.5 else 1.0,
    }
