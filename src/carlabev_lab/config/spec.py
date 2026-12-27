from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WrapperRef(Spec):
    """An extra gymnasium wrapper applied on top of the simulator chain."""

    target: str
    params: dict[str, Any] = Field(default_factory=dict)


class SceneLibrarySpec(Spec):
    """Explicit scene-library settings forwarded to `CarlaBEV.config.EnvConfig`."""

    enabled: bool = False
    path: str | None = None
    read_only: bool = True
    require_hit: bool = True
    generator_version: str | None = None

    @model_validator(mode="after")
    def _path_required_when_enabled(self):
        if self.enabled and not self.path:
            raise ValueError("scene_library.path is required when enabled=True")
        return self


class EnvSpec(Spec):
    map_name: str = "Town01"
    size: int = 128
    fps: int = 60
    obs_mode: str = "bev_semantic"
    semantic_mask_ch: str = "7-class"
    obs_size: tuple[int, int] = (128, 128)
    """The simulator's native raster (0.5 m per pixel): no resampling, so small
    classes such as pedestrians are never lost. Kept equal to the simulator's
    default by a test."""
    frame_stack: int = 4
    temporal_fusion_mode: str = "stack"
    fov_masked: bool = True
    ego_anchor: tuple[float, float] = (0.5, 0.5)
    action_profile_id: str
    reward_profile_id: str = "carl_base_v1"
    traffic_enabled: bool = True
    physics_dt: float | None = None
    action_repeat: int = 1
    max_episode_duration_s: float | None = 120.0
    scenes_path: str = "assets/scenes"
    route_direction_metrics: bool = True
    vector: Literal["sync", "async"] = "async"
    scene_library: SceneLibrarySpec = Field(default_factory=SceneLibrarySpec)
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
    seed_namespace: Literal["train", "tuning"] = "train"
    """Seed range the study's runs must use (`tracking.seeding.SEED_NAMESPACES`):
    `train` for runs that support claims, `tuning` for decision-making runs such
    as ablations, so the two never share a seed."""

    @model_validator(mode="after")
    def _strict_library_protocols(self):
        protocols = (self.train, *self.eval.protocols)
        if not any(ref.name == "library" for ref in protocols):
            return self
        lib = self.env.scene_library
        if not lib.enabled or not lib.path:
            raise ValueError(
                "library protocol requires env.scene_library.enabled=True and a path"
            )
        if "exploratory" not in self.tags and not (lib.read_only and lib.require_hit):
            raise ValueError(
                "library protocol requires read_only=True and require_hit=True "
                "(add tag 'exploratory' to opt out)"
            )
        return self
