"""DQN on a discrete action space, with the Double-DQN target by default.

The online network picks the next action and the target network scores it
(``double_q=True``), which removes most of the overestimation of the plain
``max`` target; with 30 actions that bias is large. Huber loss, Adam with
gradient clipping, a target network updated by hard copies every
``target_update_every`` environment steps or by Polyak averaging, and
epsilon-greedy exploration decayed linearly over environment steps.
No prioritized replay, dueling heads or n-step returns.
"""

import copy
from typing import Literal

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import nn
from torch.nn import functional as F

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.algorithms.off_policy import (
    OffPolicy,
    OffPolicyParams,
    bootstrap_target,
)
from carlabev_lab.models.q_network import QNetwork, q_network_config
from carlabev_lab.policies.greedy import GreedyPolicy


class Params(OffPolicyParams):
    learning_rate: float = Field(1e-4, gt=0)
    double_q: bool = True
    """Double-DQN target (online network selects, target network evaluates)."""
    huber_delta: float = Field(1.0, gt=0)
    max_grad_norm: float = Field(10.0, gt=0)
    target_update: Literal["hard", "polyak"] = "hard"
    target_update_every: int = Field(8_000, gt=0)
    """Environment steps between hard copies of the online network."""
    tau: float = Field(0.005, gt=0, le=1)
    """Polyak weight of the online network at each update."""
    eps_start: float = Field(1.0, ge=0, le=1)
    eps_end: float = Field(0.05, ge=0, le=1)
    eps_fraction: float = Field(0.1, gt=0, le=1)
    """Fraction of ``total_timesteps`` over which epsilon decays linearly."""

    @model_validator(mode="after")
    def _epsilon_decays(self):
        if self.eps_end > self.eps_start:
            raise ValueError("eps_end must not exceed eps_start")
        return self


def td_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_target: torch.Tensor,
    gamma: float,
    *,
    next_online: torch.Tensor | None = None,
) -> torch.Tensor:
    """Targets from next-state action values ``(B, actions)``.

    With ``next_online`` (Double DQN) the online values choose the action and
    the target values score it; without, the target's maximum is used.
    """
    if next_online is None:
        next_values = next_target.max(dim=1).values
    else:
        choice = next_online.argmax(dim=1, keepdim=True)
        next_values = next_target.gather(1, choice).squeeze(1)
    return bootstrap_target(rewards, next_values, terminated, gamma)


@ALGORITHMS.register("dqn")
class DQN(OffPolicy):
    Params = Params
    action_spaces = ("discrete",)

    def build(self) -> None:
        p = self.params
        config = q_network_config(
            self.observation_space,
            self.action_space,
            channels=p.channels,
            features=p.fc_size,
        )
        self.online = QNetwork(config).to(self.device)
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=p.learning_rate)
        self.next_target_update = p.target_update_every

    def epsilon(self) -> float:
        p = self.params
        progress = self.global_step / (p.eps_fraction * p.total_timesteps)
        return p.eps_start + min(1.0, progress) * (p.eps_end - p.eps_start)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> np.ndarray:
        greedy = self.online(obs).argmax(dim=1).cpu().numpy()
        # Both draws every step, so the generator advances the same way
        # whatever the outcome.
        explore = self.rng.random(self.num_envs) < self.epsilon()
        uniform = self.rng.integers(0, self.action_space.n, size=self.num_envs)
        return np.where(explore, uniform, greedy)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        p = self.params
        values = self.online(batch["obs"])
        taken = values.gather(1, batch["actions"].long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_target = self.target(batch["next_obs"])
            next_online = self.online(batch["next_obs"]) if p.double_q else None
            targets = td_targets(
                batch["rewards"],
                batch["terminated"],
                next_target,
                p.gamma,
                next_online=next_online,
            )
        loss = F.huber_loss(taken, targets, delta=p.huber_delta)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(
            nn.utils.clip_grad_norm_(self.online.parameters(), p.max_grad_norm)
        )
        self.optimizer.step()
        self._update_target()
        return {
            "loss/td": loss.item(),
            "q/taken_mean": taken.mean().item(),
            "q/target_mean": targets.mean().item(),
            "diagnostics/grad_norm": grad_norm,
        }

    @torch.no_grad()
    def _update_target(self) -> None:
        p = self.params
        if p.target_update == "polyak":
            for target, online in zip(
                self.target.parameters(), self.online.parameters(), strict=True
            ):
                target.lerp_(online, p.tau)
        elif self.global_step >= self.next_target_update:
            self.target.load_state_dict(self.online.state_dict())
            every = p.target_update_every
            self.next_target_update = (self.global_step // every + 1) * every

    def schedule_metrics(self) -> dict[str, float]:
        return {"schedule/epsilon": self.epsilon()}

    def policy(self) -> GreedyPolicy:
        return GreedyPolicy(self.online, f"dqn@{self.global_step}")

    def learner_state(self) -> dict:
        return {
            "algorithm": "dqn",
            "model_config": self.online.config,
            "model": self.online.state_dict(),
            "target_model": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "next_target_update": self.next_target_update,
        }

    def load_learner_state(self, state: dict) -> None:
        self.online.load_state_dict(state["model"])
        self.target.load_state_dict(state["target_model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.next_target_update = state["next_target_update"]
