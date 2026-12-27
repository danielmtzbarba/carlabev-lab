import numpy as np
import torch

from carlabev_lab.models.sac import SACNetwork


class SquashedGaussianPolicy:
    """SAC's actor: the squashed mean when deterministic, a sample otherwise."""

    def __init__(
        self, model: SACNetwork, policy_id: str, *, deterministic: bool = True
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
        action, _ = self.model.actor.sample(
            features, deterministic=self.mode == "deterministic"
        )
        return action.cpu().numpy()
