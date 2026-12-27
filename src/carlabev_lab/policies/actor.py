import numpy as np
import torch

from carlabev_lab.models.actor_critic import ActorCritic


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
