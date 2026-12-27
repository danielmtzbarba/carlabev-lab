"""SAC-Discrete: soft actor-critic on a discrete action space.

The categorical policy makes every expectation over actions exact, so nothing
is sampled inside the update: the soft value of the next state is
``sum_a' pi(a'|s') [min Q_target(s', a') - alpha log pi(a'|s')]``, the actor
minimises ``sum_a pi(a|s) [alpha log pi(a|s) - min Q(s, a)]`` and alpha is
tuned towards a target entropy of ``target_entropy_ratio * log |A|``.
Encoder sharing, the Polyak target and the alpha rule are those of `SAC`.
"""

import copy
import math

import numpy as np
import torch
from pydantic import Field
from torch.nn import functional as F

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.algorithms import sac
from carlabev_lab.algorithms.off_policy import bootstrap_target
from carlabev_lab.models.sac_discrete import SACDiscreteNetwork, sac_discrete_config
from carlabev_lab.policies.categorical import CategoricalPolicy


class Params(sac.Params):
    target_entropy_ratio: float = Field(0.98, gt=0, le=1)
    """Target entropy as a fraction of the uniform policy's, ``log |A|``;
    ``target_entropy`` overrides it."""


def discrete_soft_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_probs: torch.Tensor,
    next_log_probs: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    alpha: torch.Tensor | float,
    gamma: float,
) -> torch.Tensor:
    """``r + gamma * sum_a' pi(a') [min(Q1', Q2')(a') - alpha log pi(a')]``,
    without the bootstrap only where the episode terminated; inputs after the
    rewards are ``(B, actions)``."""
    soft = torch.min(next_q1, next_q2) - alpha * next_log_probs
    next_values = (next_probs * soft).sum(dim=-1)
    return bootstrap_target(rewards, next_values, terminated, gamma)


@ALGORITHMS.register("sac_discrete")
class SACDiscrete(sac.SAC):
    Params = Params
    action_spaces = ("discrete",)

    def build(self) -> None:
        p = self.params
        config = sac_discrete_config(
            self.observation_space,
            self.action_space,
            channels=p.channels,
            features=p.fc_size,
            hidden=p.hidden,
        )
        self.net = SACDiscreteNetwork(config).to(self.device)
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
            else p.target_entropy_ratio * math.log(config["actions"])
        )

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> np.ndarray:
        probs, _ = self.net.policy(self.net.encoder(obs))
        return torch.multinomial(probs, 1).squeeze(1).cpu().numpy()

    def critic_step(self, batch: dict[str, torch.Tensor]):
        alpha = self.alpha
        with torch.no_grad():
            next_probs, next_log_probs = self.net.policy(
                self.net.encoder(batch["next_obs"])
            )
            target_features = self.target.encoder(batch["next_obs"])
            targets = discrete_soft_targets(
                batch["rewards"],
                batch["terminated"],
                next_probs,
                next_log_probs,
                self.target.q1(target_features),
                self.target.q2(target_features),
                alpha,
                self.params.gamma,
            )
        features = self.net.encoder(batch["obs"])
        taken = batch["actions"].long().unsqueeze(1)
        q1 = self.net.q1(features).gather(1, taken).squeeze(1)
        q2 = self.net.q2(features).gather(1, taken).squeeze(1)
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
        """Minimise the policy's expected ``alpha log pi - min Q``; returns the
        expected log-probability per state (minus the entropy) for alpha."""
        probs, log_probs = self.net.policy(features)
        with torch.no_grad():
            min_q = self.net.min_q(features)
        loss = (probs * (self.alpha * log_probs - min_q)).sum(-1).mean()
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        expected_log_prob = (probs * log_probs).sum(-1).detach()
        return expected_log_prob, {
            "loss/actor": loss.item(),
            "policy/entropy": -expected_log_prob.mean().item(),
        }

    def policy(self) -> CategoricalPolicy:
        return CategoricalPolicy(self.net, f"sac_discrete@{self.global_step}")

    def learner_state(self) -> dict:
        return super().learner_state() | {"algorithm": "sac_discrete"}
