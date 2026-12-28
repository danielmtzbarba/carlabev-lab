"""The fixed list of episodes an evaluation plays, independent of the training seed."""

from dataclasses import dataclass
from pathlib import Path

from carlabev_lab.config.scenes import balanced_positions
from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.tracking.seeding import validate_seed

EVALUATION_SEED = 20_000


@dataclass(frozen=True)
class Episode:
    index: int
    suite: str
    seed: int
    options: dict
    split: str = "evaluation"
    variant: str = ""

    @property
    def scenario(self) -> str:
        options = self.options
        if options.get("config_file"):
            return Path(options["config_file"]).stem
        return str(
            options.get("scene_profile_id")
            or options.get("scenario_preset_id")
            or options.get("scene")
        )


def episode_list(
    protocols: list[ProtocolRef],
    *,
    count: int | None,
    seed: int = EVALUATION_SEED,
    namespace: str = "evaluation",
) -> list[Episode]:
    """``count`` episodes per protocol. From a library split played in order
    they are spread evenly over its profiles (`balanced_positions`).

    ``seed`` must come from ``namespace``: evaluation by default, the study's
    own for playing training scenes (recording)."""
    validate_seed(seed, namespace)
    episodes = []
    for position, ref in enumerate(protocols):
        suite = f"{position}:{ref.name}"
        protocol = build_protocol(ref, seed=seed, key=suite, num_envs=1)
        entries = getattr(protocol, "entries", None)
        total = len(entries) if count is None and entries is not None else count
        if total is None:
            raise ValueError(f"count is required for non-library protocol {ref.name!r}")
        if entries is not None and protocol.params.order == "sequential":
            positions = set(balanced_positions(entries, total))
        else:
            positions = set(range(total))
        for index in range(max(positions, default=-1) + 1):
            # Unselected positions are still drawn: an episode's seed and options
            # follow from its position, as in the full evaluation.
            seeds, options = protocol.reset_args([True])
            if index not in positions:
                continue
            slot_opts = options["per_slot"][0]
            split = str(
                ref.params.get("split") or slot_opts.get("scene_split") or "evaluation"
            )
            variant = ""
            if entries is not None and index < len(entries):
                variant = entries[index].variant
            episodes.append(
                Episode(index, suite, seeds[0], slot_opts, split=split, variant=variant)
            )
    return episodes
