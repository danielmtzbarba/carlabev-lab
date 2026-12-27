"""Soft actor-critic on a bounded continuous action space.

A squashed-Gaussian actor mapped onto the action bounds, twin critics with a
clipped (minimum) double-Q target, a Polyak-averaged target network and an
entropy weight alpha tuned towards a target entropy (``-dim(A)`` by default).
One encoder is shared: the critic loss trains it and the actor sees detached
features. No image augmentation (parity with PPO).
"""

import copy

import numpy as np
import torch
from pydantic import Field
from torch.nn import functional as F

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.algorithms.off_policy import (
    OffPolicy,
    OffPolicyParams,
    bootstrap_target,
)
from carlabev_lab.models.sac import SACNetwork, sac_config
from carlabev_lab.policies.squashed import SquashedGaussianPolicy


class Params(OffPolicyParams):
    learning_starts: int = 20_000
    actor_lr: float = Field(3e-4, gt=0)
    critic_lr: float = Field(3e-4, gt=0)
    alpha_lr: float = Field(3e-4, gt=0)
    tau: float = Field(0.005, gt=0, le=1)
    """Polyak weight of the online network at each update."""
    autotune: bool = True
    """Tune alpha towards ``target_entropy``; otherwise keep ``init_alpha``."""
    init_alpha: float = Field(0.1, gt=0)
    target_entropy: float | None = None
    """Default ``-dim(A)``."""
    hidden: int = Field(256, gt=0)
    """Width of the critics' hidden layer."""


def soft_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    next_log_prob: torch.Tensor,
    alpha: torch.Tensor | float,
    gamma: float,
) -> torch.Tensor:
    """``r + gamma * (min(Q1', Q2') - alpha * log pi(a'|s'))``, without the
    bootstrap only where the episode terminated."""
    soft_value = torch.min(next_q1, next_q2) - alpha * next_log_prob
    return bootstrap_target(rewards, soft_value, terminated, gamma)


@ALGORITHMS.register("sac")
class SAC(OffPolicy):
    Params = Params
    action_spaces = ("continuous",)

    def build(self) -> None:
        p = self.params
        config = sac_config(
            self.observation_space,
            self.action_space,
            channels=p.channels,
            features=p.fc_size,
            hidden=p.hidden,
        )
        self.net = SACNetwork(config).to(self.device)
        self.target = copy.deepcopy(self.net).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.net.critics(), lr=p.critic_lr)
        self.actor_optimizer = torch.optim.Adam(
            self.net.actor.parameters(), lr=p.actor_lr
        )
        self.log_alpha = torch.tensor(
            float(np.log(p.init_alpha)), device=self.device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=p.alpha_lr)
        self.target_entropy = (
            p.target_entropy
            if p.target_entropy is not None
            else -float(config["actions"])
        )

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.detach().exp()

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> np.ndarray:
        action, _ = self.net.actor.sample(self.net.encoder(obs))
        return action.cpu().numpy()

    # --- update --------------------------------------------------------------

    def critic_step(self, batch: dict[str, torch.Tensor]):
        """Fit both critics (and the encoder) to the soft Bellman target.
        Returns the batch's encoder features, detached, for the actor."""
        alpha = self.alpha
        with torch.no_grad():
            next_action, next_log_prob = self.net.actor.sample(
                self.net.encoder(batch["next_obs"])
            )
            target_features = self.target.encoder(batch["next_obs"])
            targets = soft_targets(
                batch["rewards"],
                batch["terminated"],
                self.target.q1(target_features, next_action),
                self.target.q2(target_features, next_action),
                next_log_prob,
                alpha,
                self.params.gamma,
            )
        features = self.net.encoder(batch["obs"])
        actions = batch["actions"].float()
        q1, q2 = self.net.q1(features, actions), self.net.q2(features, actions)
        loss = F.mse_loss(q1, targets) + F.mse_loss(q2, targets)
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()
        metrics = {
            "loss/critic": loss.item(),
            "q/mean": (0.5 * (q1 + q2)).mean().item(),
            "q/target_mean": targets.mean().item(),
        }
        return features.detach(), metrics

    def actor_step(self, features: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Maximise ``min Q - alpha log pi`` on detached features; returns the
        log-probabilities for the alpha step."""
        action, log_prob = self.net.actor.sample(features)
        loss = (self.alpha * log_prob - self.net.min_q(features, action)).mean()
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        return log_prob.detach(), {
            "loss/actor": loss.item(),
            "policy/entropy": -log_prob.mean().item(),
        }

    def alpha_step(self, log_prob: torch.Tensor) -> dict:
        """Raise alpha when the entropy is below its target, lower it above."""
        if self.params.autotune:
            loss = -(self.log_alpha * (log_prob + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            loss.backward()
            self.alpha_optimizer.step()
        return {"policy/alpha": self.alpha.item()}

    @torch.no_grad()
    def update_target(self) -> None:
        for target, online in zip(
            self.target.parameters(), self.net.parameters(), strict=True
        ):
            target.lerp_(online, self.params.tau)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        features, metrics = self.critic_step(batch)
        log_prob, actor_metrics = self.actor_step(features)
        metrics |= actor_metrics | self.alpha_step(log_prob)
        self.update_target()
        return metrics

    # --- policy and state ----------------------------------------------------

    def policy(self) -> SquashedGaussianPolicy:
        return SquashedGaussianPolicy(self.net, f"sac@{self.global_step}")

    def learner_state(self) -> dict:
        return {
            "algorithm": "sac",
            "model_config": self.net.config,
            "model": self.net.state_dict(),
            "target_model": self.target.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }

    def load_learner_state(self, state: dict) -> None:
        self.net.load_state_dict(state["model"])
        self.target.load_state_dict(state["target_model"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
