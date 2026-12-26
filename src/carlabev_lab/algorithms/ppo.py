import time
from collections import deque
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.algorithms.normalize import RunningStats
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.models.actor_critic import build_actor_critic, model_config
from carlabev_lab.policies.actor import ActorPolicy

Decay = Literal["linear", "cosine", "exp", "constant"]
MIN_MINIBATCH = 256


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_timesteps: int = 5_000_000
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.9
    num_steps: int = 256
    num_minibatches: int = 4
    update_epochs: int = 6
    ent_coef: float = 0.015
    ent_decay_factor: float = 0.2
    ent_decay: Decay = "cosine"
    vf_coef: float = 0.65
    vf_decay_factor: float = 0.85
    vf_decay: Decay = "linear"
    clip_coef: float = 0.18
    clip_decay_factor: float = 0.65
    clip_decay: Decay = "cosine"
    clip_vloss: bool = True
    norm_adv: bool = True
    target_kl: float | None = 0.015
    max_grad_norm: float = 0.4
    channels: list[int] = [32, 64, 64]
    fc_size: int = 512
    reward: Literal["clip", "normalize"] = "clip"
    """clip: to [-1, 1]. normalize: divide by the running std of the discounted return."""
    normalize_returns: bool = False
    """Train the critic on standardised returns and map its outputs back for GAE."""
    continuous_head: Literal["squashed_gaussian", "beta"] = "squashed_gaussian"
    """Policy head for continuous actions: the (gas, steer, brake) squashed
    Gaussian, or a Beta distribution on any bounded space (e.g. Continuous2D)."""


def decayed(start: float, factor: float, progress: float, mode: Decay) -> float:
    end = start * factor
    if mode == "linear":
        return start + (end - start) * progress
    if mode == "cosine":
        return end + (start - end) * 0.5 * (1 + np.cos(np.pi * progress))
    if mode == "exp":
        return end + (start - end) * np.exp(-5 * progress)
    return start


def _slot_value(mapping: dict | None, key: str, slot: int, default=None):
    if not mapping or key not in mapping:
        return default
    mask = mapping.get(f"_{key}")
    if mask is not None and not mask[slot]:
        return default
    return mapping[key][slot]


def _explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y <= 1e-12:
        return float("nan")
    return float(1.0 - np.var(y_true - y_pred) / var_y)


@ALGORITHMS.register("ppo")
class PPO:
    Params = Params

    def __init__(self, params: Params, context: TrainContext):
        self.params = params
        self.envs = context.envs
        self.protocol = context.protocol
        self.rng = context.rng
        self.device = context.device
        num_envs = self.envs.num_envs

        self.batch_size = num_envs * params.num_steps
        self.minibatch_size = self.batch_size // params.num_minibatches
        if self.minibatch_size < MIN_MINIBATCH:
            self.minibatch_size = min(MIN_MINIBATCH, self.batch_size)
        self.iterations = max(1, params.total_timesteps // self.batch_size)

        self.model = build_actor_critic(
            model_config(
                self.envs.single_observation_space,
                self.envs.single_action_space,
                channels=params.channels,
                features=params.fc_size,
                continuous_head=params.continuous_head,
            )
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=params.learning_rate, eps=1e-5
        )

        self.global_step = 0
        self.iteration = 0
        self.returns = deque(maxlen=50)
        self.lengths = deque(maxlen=50)
        self.successes = deque(maxlen=50)
        self.collisions = deque(maxlen=50)
        self.timeouts = deque(maxlen=50)
        self.route_completions = deque(maxlen=50)
        self.episodes: list[dict] = []
        self.return_stats = RunningStats()
        self.value_stats = RunningStats()
        self.discounted = np.zeros(num_envs)
        self.slot_scene_keys: list[str | None] = [None] * num_envs
        self.slot_cache_hits: list[bool | None] = [None] * num_envs
        self._iter_resets = 0
        self._iter_cache_obs = 0
        self._iter_cache_hits = 0
        self._allocate(num_envs)
        self.next_obs = None

    def _allocate(self, num_envs: int) -> None:
        steps = (self.params.num_steps, num_envs)
        space = self.envs.single_observation_space
        dtype = torch.from_numpy(np.zeros(0, dtype=space.dtype)).dtype
        self.obs = torch.zeros(steps + space.shape, dtype=dtype, device=self.device)
        action_shape = self.envs.single_action_space.shape
        action_type = torch.float32 if action_shape else torch.long
        self.actions = torch.zeros(
            steps + action_shape, dtype=action_type, device=self.device
        )
        self.log_probs, self.rewards, self.dones, self.values = (
            torch.zeros(steps, device=self.device) for _ in range(4)
        )

    @property
    def finished(self) -> bool:
        return self.iteration >= self.iterations

    def policy(self) -> ActorPolicy:
        return ActorPolicy(self.model, f"ppo@{self.global_step}")

    def pop_episodes(self) -> list[dict]:
        episodes, self.episodes = self.episodes, []
        return episodes

    # --- rollout ---------------------------------------------------------

    def _tensor(self, array, dtype=torch.float32):
        return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

    def _reset(self, mask: np.ndarray):
        mask = np.asarray(mask, dtype=bool)
        seeds, options = self.protocol.reset_args(mask)
        obs, reset_info = self.envs.reset(seed=seeds, options=options)
        info = reset_info if isinstance(reset_info, dict) else {}
        cache = info.get("scene_cache")
        descriptor = info.get("scene_descriptor")
        for slot in np.flatnonzero(mask):
            self._iter_resets += 1
            hit = _slot_value(cache, "hit", slot)
            if hit is not None:
                hit_bool = bool(hit)
                self.slot_cache_hits[slot] = hit_bool
                self._iter_cache_obs += 1
                self._iter_cache_hits += int(hit_bool)
            else:
                self.slot_cache_hits[slot] = None
            key = _slot_value(descriptor, "scene_key", slot) or _slot_value(
                cache, "scene_key", slot
            )
            self.slot_scene_keys[slot] = str(key) if key else None
        return obs

    def _restart(self) -> None:
        self.next_obs = self._reset(np.ones(self.envs.num_envs, dtype=bool))
        self.next_done = np.zeros(self.envs.num_envs, dtype=bool)
        self.discounted[:] = 0.0

    def _denormalize(self, values):
        if not self.params.normalize_returns:
            return values
        return values * self.value_stats.std + self.value_stats.mean

    def _reward(self, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        if self.params.reward == "clip":
            return np.clip(reward, -1, 1)
        self.discounted = self.discounted * self.params.gamma + reward
        self.return_stats.update(self.discounted)
        self.discounted[done] = 0.0
        return np.clip(reward / (self.return_stats.std + 1e-8), -10, 10)

    def _record(
        self,
        info: dict,
        done: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
    ) -> None:
        episode = info["episode_info"]
        for slot in np.flatnonzero(done):
            ret = float(episode["return"][slot])
            length = int(episode["length"][slot])
            termination = str(episode["termination"][slot])
            raw_progress = _slot_value(episode, "final_progress", slot)
            route_completion = (
                float(np.clip(float(raw_progress), 0.0, 1.0))
                if raw_progress is not None
                else None
            )
            self.returns.append(ret)
            self.lengths.append(length)
            self.successes.append(float(termination == "success"))
            self.collisions.append(float(termination == "collision"))
            self.timeouts.append(float(termination == "max_actions"))
            if route_completion is not None:
                self.route_completions.append(route_completion)
            row = {
                "step": self.global_step,
                "return": ret,
                "length": length,
                "termination": termination,
                "terminated": bool(terminated[slot]),
                "truncated": bool(truncated[slot]),
            }
            if route_completion is not None:
                row["route_completion"] = route_completion
            if self.slot_scene_keys[slot] is not None:
                row["scene_key"] = self.slot_scene_keys[slot]
            if self.slot_cache_hits[slot] is not None:
                row["cache_hit"] = self.slot_cache_hits[slot]
            self.episodes.append(row)

    @torch.no_grad()
    def _collect(self) -> None:
        for step in range(self.params.num_steps):
            self.global_step += self.envs.num_envs
            self.obs[step] = torch.as_tensor(self.next_obs, device=self.device)
            self.dones[step] = self._tensor(self.next_done)

            raw, action, log_prob, _, value = self.model.act(self.obs[step])
            self.actions[step] = raw
            self.log_probs[step] = log_prob
            self.values[step] = self._denormalize(value)

            obs, reward, terminated, truncated, info = self.envs.step(
                action.cpu().numpy()
            )
            terminated = np.asarray(terminated, dtype=bool)
            truncated = np.asarray(truncated, dtype=bool)
            done = terminated | truncated
            self.rewards[step] = self._tensor(self._reward(reward, done))
            # Time limits are not terminal: bootstrap from the final observation.
            if truncated.any():
                final = torch.as_tensor(obs[truncated], device=self.device)
                self.rewards[step, self._tensor(truncated, torch.bool)] += (
                    self.params.gamma * self._denormalize(self.model.value(final))
                )
            if done.any():
                self._record(info, done, terminated, truncated)
                self.protocol.update(sum(self.returns) / len(self.returns))
                obs = self._reset(done)
            self.next_obs, self.next_done = obs, done

    @torch.no_grad()
    def _advantages(self):
        next_value = self._denormalize(
            self.model.value(torch.as_tensor(self.next_obs, device=self.device))
        )
        advantages = torch.zeros_like(self.rewards)
        last = torch.zeros_like(next_value)
        for t in reversed(range(self.params.num_steps)):
            if t == self.params.num_steps - 1:
                alive = 1.0 - self._tensor(self.next_done)
                following = next_value
            else:
                alive = 1.0 - self.dones[t + 1]
                following = self.values[t + 1]
            delta = (
                self.rewards[t] + self.params.gamma * following * alive - self.values[t]
            )
            last = delta + self.params.gamma * self.params.gae_lambda * alive * last
            advantages[t] = last
        return advantages, advantages + self.values

    # --- update ----------------------------------------------------------

    def _update(self, advantages, returns, clip: float, ent: float, vf: float):
        p = self.params
        raw_values = self.values.reshape(-1)
        raw_returns = returns.reshape(-1)
        raw_values_np = raw_values.detach().cpu().numpy()
        raw_returns_np = raw_returns.detach().cpu().numpy()
        explained_var = _explained_variance(raw_values_np, raw_returns_np)

        values = raw_values
        returns = raw_returns
        if p.normalize_returns:
            self.value_stats.update(raw_returns_np)
            mean, std = self.value_stats.mean, self.value_stats.std + 1e-8
            values, returns = (values - mean) / std, (returns - mean) / std
        obs = self.obs.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        log_probs = self.log_probs.reshape(-1)
        advantages = advantages.reshape(-1)

        policy_losses, value_losses, entropies = [], [], []
        kls, clipfracs, grad_norms = [], [], []
        epochs_run = 0

        for _ in range(p.update_epochs):
            epochs_run += 1
            order = self.rng.permutation(self.batch_size)
            for start in range(0, self.batch_size, self.minibatch_size):
                batch = order[start : start + self.minibatch_size]
                _, _, new_log_prob, entropy, new_value = self.model.act(
                    obs[batch], actions[batch]
                )
                log_ratio = new_log_prob - log_probs[batch]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1.0).abs() > clip).float().mean().item()

                adv = advantages[batch]
                if p.norm_adv:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = torch.max(
                    -adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)
                ).mean()

                error = (new_value - returns[batch]) ** 2
                if p.clip_vloss:
                    clipped = values[batch] + (new_value - values[batch]).clamp(
                        -clip, clip
                    )
                    error = torch.max(error, (clipped - returns[batch]) ** 2)
                value_loss = 0.5 * error.mean()

                loss = policy_loss - ent * entropy.mean() + vf * value_loss
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = float(
                    nn.utils.clip_grad_norm_(self.model.parameters(), p.max_grad_norm)
                )
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                kls.append(kl)
                clipfracs.append(clipfrac)
                grad_norms.append(grad_norm)
            if p.target_kl is not None and kl > p.target_kl:
                break

        metrics = {
            "loss/policy": float(np.mean(policy_losses)),
            "loss/value": float(np.mean(value_losses)),
            "loss/entropy": float(np.mean(entropies)),
            "loss/kl": float(np.mean(kls)),
            "diagnostics/clipfrac": float(np.mean(clipfracs)),
            "diagnostics/grad_norm": float(np.mean(grad_norms)),
            "diagnostics/epochs_run": float(epochs_run),
            "diagnostics/value_mean": float(np.mean(raw_values_np)),
            "diagnostics/return_mean": float(np.mean(raw_returns_np)),
            "diagnostics/return_std": float(np.std(raw_returns_np)),
        }
        if np.isfinite(explained_var):
            metrics["diagnostics/explained_variance"] = explained_var
        if p.reward == "normalize":
            metrics["diagnostics/reward_norm_std"] = float(self.return_stats.std)
        if p.normalize_returns:
            metrics["diagnostics/value_norm_mean"] = float(self.value_stats.mean)
            metrics["diagnostics/value_norm_std"] = float(self.value_stats.std)
        return metrics

    def step(self) -> dict[str, float]:
        self._iter_resets = 0
        self._iter_cache_obs = 0
        self._iter_cache_hits = 0
        if self.next_obs is None:
            self._restart()
        p, started = self.params, time.perf_counter()
        progress = self.iteration / self.iterations
        lr = (1 - progress) * p.learning_rate if p.anneal_lr else p.learning_rate
        if p.anneal_lr:
            self.optimizer.param_groups[0]["lr"] = lr
        ent = decayed(p.ent_coef, p.ent_decay_factor, progress, p.ent_decay)
        vf = decayed(p.vf_coef, p.vf_decay_factor, progress, p.vf_decay)
        clip = decayed(p.clip_coef, p.clip_decay_factor, progress, p.clip_decay)

        t_collect = time.perf_counter()
        self._collect()
        collect_s = time.perf_counter() - t_collect

        t_update = time.perf_counter()
        metrics = self._update(*self._advantages(), clip, ent, vf)
        update_s = time.perf_counter() - t_update

        self.iteration += 1
        elapsed = time.perf_counter() - started
        metrics["speed/steps_per_second"] = self.batch_size / elapsed
        metrics["speed/collect_s"] = collect_s
        metrics["speed/update_s"] = update_s
        metrics["schedule/lr"] = float(lr)
        metrics["schedule/ent_coef"] = float(ent)
        metrics["schedule/vf_coef"] = float(vf)
        metrics["schedule/clip_coef"] = float(clip)
        if self._iter_resets > 0:
            metrics["cache/resets"] = float(self._iter_resets)
        if self._iter_cache_obs > 0:
            metrics["cache/hit_rate"] = self._iter_cache_hits / self._iter_cache_obs
        if self.returns:
            metrics["episode/return"] = sum(self.returns) / len(self.returns)
            metrics["episode/length"] = sum(self.lengths) / len(self.lengths)
            metrics["episode/success_rate"] = sum(self.successes) / len(self.successes)
            metrics["episode/collision_rate"] = sum(self.collisions) / len(
                self.collisions
            )
            metrics["episode/timeout_rate"] = sum(self.timeouts) / len(self.timeouts)
        if self.route_completions:
            metrics["episode/route_completion"] = sum(self.route_completions) / len(
                self.route_completions
            )
        return metrics

    # --- resume ----------------------------------------------------------

    def snapshot(self) -> dict:
        state = {
            "model_config": self.model.config,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if "cuda" in self.device else None,
            "protocol": self.protocol.state_dict(),
            "returns": list(self.returns),
            "lengths": list(self.lengths),
            "successes": list(self.successes),
            "collisions": list(self.collisions),
            "timeouts": list(self.timeouts),
            "route_completions": list(self.route_completions),
            "return_stats": self.return_stats.state_dict(),
            "value_stats": self.value_stats.state_dict(),
            "global_step": self.global_step,
            "iteration": self.iteration,
        }
        # Simulator state is not saved, so both sides continue from fresh episodes.
        self._restart()
        return state

    def restore(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None and "cuda" in self.device:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        self.protocol.load_state_dict(state["protocol"])
        self.returns = deque(state["returns"], maxlen=50)
        self.lengths = deque(state.get("lengths", []), maxlen=50)
        self.successes = deque(state.get("successes", []), maxlen=50)
        self.collisions = deque(state.get("collisions", []), maxlen=50)
        self.timeouts = deque(state.get("timeouts", []), maxlen=50)
        self.route_completions = deque(state.get("route_completions", []), maxlen=50)
        self.return_stats.load_state_dict(state["return_stats"])
        self.value_stats.load_state_dict(state["value_stats"])
        self.global_step = state["global_step"]
        self.iteration = state["iteration"]
        self._restart()
