"""Behaviour cloning: PPO's actor-critic fitted to an expert's recorded actions.

The learner never sees an environment: it gets demonstrations in
``TrainContext.dataset`` (`data.demonstrations.Demonstrations`, or anything
with the same interface). It trains the encoder and the actor by cross-entropy
on the expert's discrete actions, without reweighting the classes; the critic
keeps its initial weights. Checkpoints hold what PPO's do to a reader
(``model_config``, ``model``, ``global_step``), so they load and evaluate
unchanged.

``global_step`` and ``total_timesteps`` count gradient steps: nothing is
driven while learning.
"""

import time

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.nn import functional as F

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.algorithms.off_policy import unpack_observations
from carlabev_lab.core.algorithm import FROM_DATASET, TrainContext
from carlabev_lab.models.actor_critic import build_actor_critic, model_config
from carlabev_lab.policies.actor import ActorPolicy


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_timesteps: int = Field(gt=0)
    """Gradient steps. No default: a pilot on tuning seeds fixes it."""
    learning_rate: float = Field(3e-4, gt=0)
    batch_size: int = Field(256, gt=0)
    steps_per_iteration: int = Field(50, gt=0)
    """Gradient steps per `step()`, i.e. between two metric reports."""
    channels: list[int] = [32, 64, 64]
    fc_size: int = 512
    """The network's sizes: PPO's defaults, kept equal by a test."""


@ALGORITHMS.register("bc")
class BC:
    Params = Params
    action_spaces = ("discrete",)
    learns_from = FROM_DATASET
    checkpoint_every = 10_000
    eval_every = 10_000
    """Both in gradient steps."""

    def __init__(self, params: Params, context: TrainContext):
        data = context.dataset
        if data is None:
            raise ValueError(
                "bc learns from recorded demonstrations: it needs a dataset "
                "(see drl data record), not environments"
            )
        space = data.action_space
        if not hasattr(space, "n"):
            raise ValueError(
                f"bc learns discrete actions; this dataset's action space is {space}"
            )
        labels = np.asarray(data.expert_actions)
        if not len(labels) or labels.min() < 0 or labels.max() >= space.n:
            raise ValueError(f"the dataset's labels are not actions of {space}")

        self.params = params
        self.data = data
        self.rng = context.rng
        self.device = context.device
        self.packed = torch.device(self.device).type != "cpu"
        """Move batches encoded and decode them on the device (about 8x less
        data for masks); on the CPU numpy decodes them faster."""
        self.majority_accuracy = float(np.bincount(labels).max() / len(labels))
        self.model = build_actor_critic(
            model_config(
                data.observation_space,
                space,
                channels=params.channels,
                features=params.fc_size,
            )
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            [*self.model.encoder.parameters(), *self.model.actor.parameters()],
            lr=params.learning_rate,
            eps=1e-5,
        )
        self.global_step = 0

    @staticmethod
    def budget_unit(params: Params, num_envs: int) -> int:
        """One gradient step: every budget is reached exactly."""
        return 1

    @property
    def finished(self) -> bool:
        return self.global_step >= self.params.total_timesteps

    def policy(self) -> ActorPolicy:
        return ActorPolicy(self.model, f"bc@{self.global_step}")

    def pop_episodes(self) -> list[dict]:
        """Nothing is driven while learning."""
        return []

    def batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Observations and the expert's actions, on the device."""
        drawn = self.data.sample(self.params.batch_size, self.rng, packed=self.packed)
        obs = torch.as_tensor(drawn["obs"], device=self.device)
        if self.packed:
            obs = unpack_observations(obs, self.data)
        actions = torch.as_tensor(
            drawn["expert_action"], dtype=torch.long, device=self.device
        )
        return obs, actions

    def step(self) -> dict[str, float]:
        started = time.perf_counter()
        steps = min(
            self.params.steps_per_iteration,
            self.params.total_timesteps - self.global_step,
        )
        losses, accuracies = [], []
        for _ in range(steps):
            obs, actions = self.batch()
            logits = self.model.actor(self.model.encoder(obs))
            loss = F.cross_entropy(logits, actions)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.global_step += 1
            losses.append(loss.detach())
            accuracies.append((logits.detach().argmax(-1) == actions).float().mean())
        return {
            "loss/cross_entropy": torch.stack(losses).mean().item(),
            "diagnostics/accuracy": torch.stack(accuracies).mean().item(),
            "diagnostics/majority_accuracy": self.majority_accuracy,
            "speed/steps_per_second": steps / (time.perf_counter() - started),
        }

    # --- resume ----------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "algorithm": "bc",
            "model_config": self.model.config,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "dataset": self.data.fingerprint,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if "cuda" in self.device else None,
        }

    def restore(self, state: dict) -> None:
        if state.get("dataset") != self.data.fingerprint:
            raise ValueError(
                "this checkpoint learned from other demonstrations (another "
                "recording or other episodes): resume it on the same ones"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["global_step"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None and "cuda" in self.device:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
