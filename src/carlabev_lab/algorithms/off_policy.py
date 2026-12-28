"""The loop shared by the off-policy learners (DQN, SAC, SAC-Discrete).

It owns what the learners have in common: acting in the vector envs with
masked manual resets through the train protocol, environment-step counting
identical to PPO (``num_envs`` per vector step), the replay buffer, the warm-up
with random actions, the update-to-data ratio and resuming. A learner adds its
networks and implements `act`, `update`, `policy` and its part of the state.

Episodes that end by a time limit are not terminal: targets bootstrap through
truncations and through the cuts made when a checkpoint restarts the envs
(`bootstrap_target` masks termination only).
"""

import time
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from carlabev_lab.algorithms.replay import ReplayBuffer
from carlabev_lab.algorithms.rollout import EpisodeTracker
from carlabev_lab.core.algorithm import FROM_ENVS, REPLAY_STATE_KEY, TrainContext
from carlabev_lab.core.policy import Policy


class OffPolicyParams(BaseModel):
    """Settings every off-policy learner shares; learners extend them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_timesteps: int = 4_999_680
    """Environment steps, counted over all envs as for PPO; the same default
    budget as PPO's."""
    buffer_frames: int = 500_000
    """Replay capacity in environment steps (frames) over all envs."""
    batch_size: int = 256
    gamma: float = 0.995
    learning_starts: int = 50_000
    """Environment steps of uniformly random actions before the first update."""
    train_every_env_steps: int = 4
    gradient_steps: int = 1
    """``gradient_steps`` updates per ``train_every_env_steps`` environment steps."""
    steps_per_iteration: int = 64
    """Vector steps per `step()`, i.e. between two metric reports."""
    reward: Literal["clip", "raw"] = "clip"
    """clip: to [-1, 1] when sampled (the replay keeps raw rewards)."""
    channels: list[int] = [32, 64, 64]
    fc_size: int = 512
    verify_steps: int | None = 1_000
    """Vector steps whose observations the replay checks (None: every step)."""


def bootstrap_target(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """``r + gamma * V(s')``, without the bootstrap only where the episode
    terminated. Truncated and cut episodes keep it."""
    return rewards + gamma * (1.0 - terminated.float()) * next_values


def unpack_observations(packed: torch.Tensor, buffer: ReplayBuffer) -> torch.Tensor:
    """Decode gathered replay frames ``(B, frame_stack, frame_bytes)`` on their
    device into ``uint8`` observations ``(B, *obs_shape)``; equals
    `ReplayBuffer.decode`."""
    batch = packed.shape[0]
    if buffer.encoding == "bits":
        # np.packbits order: the first value is the most significant bit.
        shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)
        bits = (packed.unsqueeze(-1) >> shifts) & 1
        frames = bits.flatten(-2)[..., : buffer.frame_size]
    else:
        frames = packed
    return frames.reshape(batch, *buffer.obs_shape)


class OffPolicy(ABC):
    """Base of the off-policy learners. See the module docstring."""

    Params = OffPolicyParams
    learns_from = FROM_ENVS
    eval_every = 1_000_000
    checkpoint_every = 250_000
    """A checkpoint carries the replay (about 6.7 GiB full at 500k frames of
    7 x 128 x 128 masks, about 7 s to save): less often than PPO's."""

    def __init__(self, params: OffPolicyParams, context: TrainContext):
        self.params = params
        self.envs = context.envs
        self.protocol = context.protocol
        self.rng = context.rng
        self.device = context.device
        self.num_envs = self.envs.num_envs
        self.action_space = self.envs.single_action_space
        self.observation_space = self.envs.single_observation_space
        self.replay = ReplayBuffer(
            params.buffer_frames,
            self.num_envs,
            self.observation_space,
            self.action_space,
            frame_stack=context.frame_stack,
            rng=self.rng,
            verify_steps=params.verify_steps,
        )
        self.tracker = EpisodeTracker(self.num_envs)
        self.global_step = 0
        self.updates = 0
        self.update_credit = 0
        """Environment steps times gradient steps not yet spent on updates,
        in units of ``train_every_env_steps`` (integers, so exact on resume)."""
        self.next_obs = None
        self.build()

    # --- learner hooks ---------------------------------------------------

    @abstractmethod
    def build(self) -> None:
        """Create networks and optimisers."""

    @abstractmethod
    def act(self, obs: torch.Tensor) -> np.ndarray:
        """Exploration actions for a batch of observations on the device."""

    @abstractmethod
    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One gradient step on a replay batch; returns its metrics."""

    @abstractmethod
    def policy(self) -> Policy: ...

    @abstractmethod
    def learner_state(self) -> dict:
        """Networks, targets, optimisers and any learned coefficients."""

    @abstractmethod
    def load_learner_state(self, state: dict) -> None: ...

    def schedule_metrics(self) -> dict[str, float]:
        """Current values of scheduled settings (e.g. exploration)."""
        return {}

    @staticmethod
    def budget_unit(params: OffPolicyParams, num_envs: int) -> int:
        """One vector step: the last one would otherwise overshoot the budget."""
        return num_envs

    # --- shared loop -------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.global_step >= self.params.total_timesteps

    def pop_episodes(self) -> list[dict]:
        return self.tracker.pop()

    @property
    def learning(self) -> bool:
        return self.global_step >= self.params.learning_starts

    def random_actions(self) -> np.ndarray:
        """Uniform actions for every env, from the learner's generator."""
        space = self.action_space
        if hasattr(space, "n"):
            return self.rng.integers(0, space.n, size=self.num_envs)
        low, high = space.low, space.high
        return self.rng.uniform(low, high, size=(self.num_envs, *space.shape)).astype(
            space.dtype
        )

    def _restart(self) -> None:
        self.next_obs = self.tracker.reset(
            self.envs, self.protocol, np.ones(self.num_envs, dtype=bool)
        )

    def sample(self) -> dict[str, torch.Tensor]:
        """A replay batch on the device.

        On an accelerator the encoded frames are moved (about 8x less data for
        masks) and decoded there; on the CPU numpy decodes them faster.
        """
        on_device = torch.device(self.device).type != "cpu"
        batch = self.replay.sample(self.params.batch_size, packed=on_device)
        rewards = batch["rewards"]
        if self.params.reward == "clip":
            rewards = np.clip(rewards, -1.0, 1.0)

        def tensor(array, dtype=None):
            return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

        def observations(array):
            if on_device:
                return unpack_observations(tensor(array), self.replay)
            return tensor(array)

        return {
            "obs": observations(batch["obs"]),
            "next_obs": observations(batch["next_obs"]),
            "actions": tensor(batch["actions"]),
            "rewards": tensor(rewards, torch.float32),
            "terminated": tensor(batch["terminated"], torch.float32),
        }

    def _vector_step(self) -> list[dict[str, float]]:
        obs = self.next_obs
        if self.learning:
            actions = self.act(torch.as_tensor(obs, device=self.device))
        else:
            actions = self.random_actions()
        next_obs, reward, terminated, truncated, info = self.envs.step(actions)
        self.global_step += self.num_envs
        terminated = np.asarray(terminated, dtype=bool)
        truncated = np.asarray(truncated, dtype=bool)
        done = terminated | truncated
        self.replay.add(obs, actions, reward, terminated, truncated, next_obs)
        if done.any():
            self.tracker.record(info, done, terminated, truncated, self.global_step)
            self.protocol.update(self.tracker.mean_return())
            next_obs = self.tracker.reset(self.envs, self.protocol, done)
        self.next_obs = next_obs

        metrics = []
        if self.learning:
            p = self.params
            self.update_credit += self.num_envs * p.gradient_steps
            while self.update_credit >= p.train_every_env_steps:
                self.update_credit -= p.train_every_env_steps
                metrics.append(self.update(self.sample()))
                self.updates += 1
        return metrics

    def step(self) -> dict[str, float]:
        self.tracker.begin_iteration()
        if self.next_obs is None:
            self._restart()
        started, first_step = time.perf_counter(), self.global_step
        update_metrics: list[dict[str, float]] = []
        for _ in range(self.params.steps_per_iteration):
            if self.finished:
                break
            update_metrics += self._vector_step()
        elapsed = time.perf_counter() - started

        metrics: dict[str, float] = {}
        for name in update_metrics[0] if update_metrics else ():
            metrics[name] = float(np.mean([m[name] for m in update_metrics]))
        metrics["speed/steps_per_second"] = (self.global_step - first_step) / elapsed
        metrics["diagnostics/updates"] = float(self.updates)
        metrics["replay/frames"] = float(len(self.replay))
        metrics.update(self.schedule_metrics())
        metrics.update(self.tracker.metrics())
        return metrics

    # --- resume ------------------------------------------------------------

    def snapshot(self) -> dict:
        if self.next_obs is not None:
            self.replay.cut(self.next_obs)
        state = {
            **self.learner_state(),
            REPLAY_STATE_KEY: self.replay.state_dict(),
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if "cuda" in self.device else None,
            "protocol": self.protocol.state_dict(),
            **self.tracker.state_dict(),
            "global_step": self.global_step,
            "updates": self.updates,
            "update_credit": self.update_credit,
        }
        # Simulator state is not saved, so both sides continue from fresh episodes.
        self._restart()
        return state

    def restore(self, state: dict) -> None:
        if REPLAY_STATE_KEY not in state:
            raise ValueError(
                "This checkpoint has no replay memory (a final checkpoint): "
                "resume from last.pt"
            )
        self.load_learner_state(state)
        self.replay.load_state_dict(state[REPLAY_STATE_KEY])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None and "cuda" in self.device:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        self.protocol.load_state_dict(state["protocol"])
        self.tracker.load_state_dict(state)
        self.global_step = state["global_step"]
        self.updates = state["updates"]
        self.update_credit = state["update_credit"]
        self._restart()
