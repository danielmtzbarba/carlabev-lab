import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import gymnasium as gym
from CarlaBEV.config import (
    EnvConfig,
    RunConfig,
    get_action_profile_spec,
    get_reward_profile_spec,
)
from CarlaBEV.envs import make_carlabev_env

from carlabev_lab.config.spec import EnvSpec, WrapperRef
from carlabev_lab.envs.slots import SlotOptions


@dataclass(frozen=True)
class VideoSpec:
    directory: Path
    name_prefix: str = "episode"
    episodes: Sequence[int] = field(default_factory=list)


def env_config(spec: EnvSpec, *, autopilot_info: bool = False) -> EnvConfig:
    """``autopilot_info`` adds the simulator's reference action to ``info``. It
    is a property of who drives, not of an experiment, so it is not in the spec.
    """
    optional = {
        name: getattr(spec, name)
        for name in ("physics_dt", "max_episode_duration_s")
        if getattr(spec, name) is not None
    }
    lib = spec.scene_library
    if lib.path is not None:
        optional["scene_library_path"] = lib.path
    if lib.generator_version is not None:
        optional["scene_library_generator_version"] = lib.generator_version
    return EnvConfig(
        **optional,
        size=spec.size,
        fps=spec.fps,
        map_name=spec.map_name,
        obs_mode=spec.obs_mode,
        obs_size=spec.obs_size,
        semantic_mask_ch=spec.semantic_mask_ch,
        temporal_fusion_mode=spec.temporal_fusion_mode,
        frame_stack=spec.frame_stack,
        fov_masked=spec.fov_masked,
        ego_anchor_x_frac=spec.ego_anchor[0],
        ego_anchor_y_frac=spec.ego_anchor[1],
        action_mode=get_action_profile_spec(spec.action_profile_id).action_mode,
        action_profile_id=spec.action_profile_id,
        reward_mode=get_reward_profile_spec(spec.reward_profile_id).family,
        reward_profile_id=spec.reward_profile_id,
        traffic_enabled=spec.traffic_enabled,
        action_repeat=spec.action_repeat,
        scenes_path=spec.scenes_path,
        route_direction_metrics_enabled=spec.route_direction_metrics,
        render_mode="rgb_array",
        scene_library_enabled=lib.enabled,
        scene_library_read_only=lib.read_only,
        scene_library_require_hit=lib.enabled and lib.require_hit,
        autopilot_info=autopilot_info,
    )


def run_config(
    spec: EnvSpec,
    *,
    num_envs: int,
    seed: int,
    video: VideoSpec | None = None,
    autopilot_info: bool = False,
) -> RunConfig:
    recording = {}
    if video is not None:
        recording = {
            "capture_video": True,
            "video_output_dir": str(video.directory),
            "video_name_prefix": video.name_prefix,
            "video_episode_indices": list(video.episodes) or None,
        }
    env = env_config(spec, autopilot_info=autopilot_info)
    return RunConfig(env=env, num_envs=num_envs, seed=seed, **recording)


def replay_frame_stack(spec: EnvSpec) -> int:
    """Frames a replay memory may split each observation into.

    ``stack`` observations are ``frame_stack`` frames along the first axis;
    fused temporal modes mix frames into channels and are stored whole.
    """
    return spec.frame_stack if spec.temporal_fusion_mode == "stack" else 1


def _wrapper(ref: WrapperRef):
    module, name = ref.target.split(":")
    return getattr(importlib.import_module(module), name)


def _build_slot_env(
    slot: int,
    cfg: RunConfig,
    evaluation: bool,
    wrappers: tuple[WrapperRef, ...],
) -> gym.Env:
    env = make_carlabev_env(slot, cfg, evaluation)()
    for ref in wrappers:
        env = _wrapper(ref)(env, **ref.params)
    return SlotOptions(env, slot)


def build_vector_env(
    spec: EnvSpec,
    *,
    num_envs: int,
    seed: int,
    evaluation: bool = False,
    video: VideoSpec | None = None,
    autopilot_info: bool = False,
) -> gym.vector.VectorEnv:
    """Same per-env chain as `CarlaBEV.envs.make_env`, plus the lab wrappers."""
    cfg = run_config(
        spec, num_envs=num_envs, seed=seed, video=video, autopilot_info=autopilot_info
    )
    wrappers = tuple(spec.wrappers)
    factories = [
        partial(_build_slot_env, slot, cfg, evaluation, wrappers)
        for slot in range(num_envs)
    ]
    if spec.vector == "async":
        return gym.vector.AsyncVectorEnv(
            factories,
            autoreset_mode=gym.vector.AutoresetMode.DISABLED,
            context="spawn",
        )
    return gym.vector.SyncVectorEnv(
        factories,
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
