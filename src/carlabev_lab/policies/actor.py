from pathlib import Path

import numpy as np
import torch

from carlabev_lab.models.actor_critic import ActorCritic, build_actor_critic


class ActorPolicy:
    def __init__(
        self, model: ActorCritic, policy_id: str, *, deterministic: bool = True
    ):
        self.model = model
        self.policy_id = policy_id
        self.mode = "deterministic" if deterministic else "stochastic"

    def reset(self, mask: np.ndarray) -> None:
        """Feed-forward policies keep no state."""

    @torch.no_grad()
    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        device = next(self.model.parameters()).device
        obs = torch.as_tensor(obs, device=device)
        action = self.model.act(obs, deterministic=self.mode == "deterministic")[1]
        return action.cpu().numpy()


def load_policy(
    checkpoint: Path, *, device: str, deterministic: bool = True
) -> tuple[ActorPolicy, int]:
    """A policy and its training step, without building any environment."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_actor_critic(state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    policy = ActorPolicy(model, str(checkpoint), deterministic=deterministic)
    return policy, state["global_step"]
