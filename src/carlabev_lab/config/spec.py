from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WrapperRef(Spec):
    """An extra gymnasium wrapper applied on top of the simulator chain."""

    target: str
    params: dict[str, Any] = Field(default_factory=dict)


class EnvSpec(Spec):
    map_name: str = "Town01"
    size: int = 128
    fps: int = 60
    obs_mode: str = "bev_semantic"
    semantic_mask_ch: str = "6-class"
    obs_size: tuple[int, int] = (96, 96)
    frame_stack: int = 4
    temporal_fusion_mode: str = "stack"
    fov_masked: bool = True
    ego_anchor: tuple[float, float] = (0.5, 0.5)
    action_profile_id: str
    reward_profile_id: str = "carl_base_v1"
    traffic_enabled: bool = True
    physics_dt: float | None = None
    action_repeat: int = 1
    max_episode_duration_s: float | None = None
    scenes_path: str = "assets/scenes"
    route_direction_metrics: bool = True
    vector: Literal["sync", "async"] = "sync"
    wrappers: list[WrapperRef] = Field(default_factory=list)


class AlgorithmSpec(Spec):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ProtocolRef(Spec):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class EvalSpec(Spec):
    protocols: list[ProtocolRef]
    episodes: int = 100
    policy_mode: str = "deterministic"


class RunSpec(Spec):
    study_id: str
    experiment: str
    env: EnvSpec
    algorithm: AlgorithmSpec
    train: ProtocolRef
    eval: EvalSpec
    tags: list[str] = Field(default_factory=list)
