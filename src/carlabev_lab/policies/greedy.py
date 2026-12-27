import numpy as np
import torch

from carlabev_lab.models.q_network import QNetwork


class GreedyPolicy:
    """The action with the highest value: deterministic evaluation of a Q-network."""

    mode = "deterministic"

    def __init__(self, model: QNetwork, policy_id: str):
        self.model = model
        self.policy_id = policy_id

    def reset(self, mask: np.ndarray) -> None:
        """Feed-forward policies keep no state."""

    @torch.no_grad()
    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        device = next(self.model.parameters()).device
        values = self.model(torch.as_tensor(obs, device=device))
        return values.argmax(-1).cpu().numpy()
