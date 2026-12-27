import numpy as np
import torch

from carlabev_lab.models.sac_discrete import SACDiscreteNetwork


class CategoricalPolicy:
    """SAC-Discrete's actor: the most probable action when deterministic, a
    sample otherwise."""

    def __init__(
        self, model: SACDiscreteNetwork, policy_id: str, *, deterministic: bool = True
    ):
        self.model = model
        self.policy_id = policy_id
        self.mode = "deterministic" if deterministic else "stochastic"

    def reset(self, mask: np.ndarray) -> None:
        """Feed-forward policies keep no state."""

    @torch.no_grad()
    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        device = next(self.model.parameters()).device
        features = self.model.encoder(torch.as_tensor(obs, device=device))
        probs, _ = self.model.policy(features)
        if self.mode == "deterministic":
            return probs.argmax(-1).cpu().numpy()
        return torch.multinomial(probs, 1).squeeze(1).cpu().numpy()
