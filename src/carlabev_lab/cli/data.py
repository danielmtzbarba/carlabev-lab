"""`drl data record`: demonstrations of the autopilot on training scenes."""

import argparse
from contextlib import closing
from pathlib import Path

import gymnasium as gym
from rich.console import Console

from carlabev_lab.cli import style
from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import (
    SceneManifest,
    default_manifest_path,
    load_manifest,
)
from carlabev_lab.config.spec import ProtocolRef, RunSpec
from carlabev_lab.core.frames import FrameCodec
from carlabev_lab.data.recorder import Dataset, Recorder
from carlabev_lab.data.scenes import file_sha256
from carlabev_lab.envs.actions import autopilot_conversion, final_action_space
from carlabev_lab.envs.factory import build_vector_env, env_config, replay_frame_stack
from carlabev_lab.tracking.fingerprint import simulator_fingerprint
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.evaluation.episodes import Episode, episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.evaluation.storage import write_episodes
from carlabev_lab.metrics.aggregate import RunningSummary
from carlabev_lab.policies.autopilot import POLICY_ID, AutopilotPolicy
from carlabev_lab.tracking.provenance import collect_provenance, write_provenance
from carlabev_lab.tracking.seeding import SEED_NAMESPACES

SHARD_EPISODES = 50
LAB_SOURCE = Path(__file__).resolve().parent
"""Where the lab's commit is read, whatever the working directory."""


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl data record")
    parser.add_argument("study", help="whose training scenes, observations and actions")
    parser.add_argument("experiment")
    parser.add_argument("--out", type=Path, required=True, help="the dataset's folder")
    parser.add_argument(
        "--episodes", type=int, help="default: each scene of the train split once"
    )
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument(
        "--vector",
        choices=("async", "sync"),
        help="override the experiment's vector env backend",
    )
    parser.add_argument(
        "--library",
        type=Path,
        help="override the scene-library .db path (and its manifest)",
    )
    parser.add_argument("--shard-episodes", type=int, default=SHARD_EPISODES)
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def _experiment(args: argparse.Namespace) -> RunSpec:
    try:
        study = load_studies(args.studies)[args.study]
        spec = study[args.experiment]
    except KeyError:
        raise SystemExit(f"Unknown experiment {args.study}/{args.experiment}") from None
    if spec.train.name != "library":
        raise SystemExit(
            f"{args.study}/{args.experiment} trains with {spec.train.name!r}: "
            "demonstrations are recorded from a scene library's train split"
        )
    if spec.env.temporal_fusion_mode == "vehicle_weighted":
        # Found here rather than at the first step that has a moving vehicle.
        raise SystemExit(
            f"{args.study}/{args.experiment}: vehicle_weighted observations are "
            "not binary, so they cannot be stored losslessly"
        )
    env, params = spec.env, dict(spec.train.params)
    if args.library is not None:
        path = args.library.resolve()
        library = env.scene_library.model_copy(update={"path": str(path)})
        env = env.model_copy(update={"scene_library": library})
        params["manifest"] = str(default_manifest_path(path))
    if args.vector is not None:
        env = env.model_copy(update={"vector": args.vector})
    if not (env.scene_library.read_only and env.scene_library.require_hit):
        raise SystemExit(
            "recording needs scene_library.read_only and require_hit: a scene "
            "that is not in the library must be an error, not a new scene"
        )
    # As the experiment trains (variation, profiles), but playing the split in
    # order: the count then says exactly which scenes are in the dataset.
    train = ProtocolRef(name="library", params={**params, "order": "sequential"})
    return spec.model_copy(update={"env": env, "train": train})


def _library(spec: RunSpec) -> tuple[SceneManifest, dict[str, str]]:
    """The library's manifest and hashes, after checking that they belong together."""
    database = Path(spec.env.scene_library.path)
    manifest_path = Path(spec.train.params["manifest"])
    for path in (database, manifest_path):
        if not path.is_file():
            raise SystemExit(f"No scene library at {path}")
    manifest = load_manifest(manifest_path)
    digest = file_sha256(database)
    if manifest.library_sha256 != digest:
        raise SystemExit(
            f"{database} is not the library {manifest_path} describes (SHA-256 "
            "differs): rebuild or verify it with drl scene"
        )
    held_out = {
        entry.scene_key
        for split, entries in manifest.splits.items()
        if split != "train"
        for entry in entries
    }
    leaked = [e for e in manifest.splits.get("train", []) if e.scene_key in held_out]
    if leaked:
        raise SystemExit(
            f"{len(leaked)} scenes of the train split are also in the tuning or "
            f"eval split of {manifest_path}: nothing is recorded from it"
        )
    return manifest, {"sha256": digest, "manifest_sha256": file_sha256(manifest_path)}


def _episodes(
    spec: RunSpec, count: int | None, seed: int
) -> tuple[list[Episode], dict[int, str]]:
    """The episodes to record and the scene each of their positions must play."""
    scenes = build_protocol(spec.train, seed=seed, key="scenes", num_envs=1).entries
    if count is not None and count < 1:
        raise SystemExit(f"--episodes must be at least 1, not {count}")
    if count is not None and count > len(scenes) and not spec.train.params.get("vary"):
        raise SystemExit(
            f"--episodes {count:,}: the train split has {len(scenes):,} scenes and "
            "this experiment does not vary them, so the rest would be exact copies"
        )
    episodes = episode_list(
        [spec.train],
        count=len(scenes) if count is None else count,
        seed=seed,
        namespace=spec.seed_namespace,
    )
    keys = {e.index: scenes[e.index % len(scenes)].scene_key for e in episodes}
    return episodes, keys


def _spaces(spec: RunSpec) -> gym.Space:
    """The observation space, from one env."""
    probe = spec.env.model_copy(update={"vector": "sync"})
    with closing(build_vector_env(probe, num_envs=1, seed=0)) as envs:
        return envs.single_observation_space


def _settings(
    spec: RunSpec,
    seed: int,
    manifest: SceneManifest,
    hashes: dict[str, str],
    codec: FrameCodec,
) -> dict:
    """Everything that decides a dataset's content. Paths and the number and
    kind of vector envs do not, so they are not here."""
    env = env_config(spec.env, autopilot_info=True).model_dump(mode="json")
    env.pop("scene_library_path", None)
    made_by = collect_provenance(LAB_SOURCE)
    commit = made_by["carlabev_commit"]
    kind, size = final_action_space(spec.env)
    return {
        "study": spec.study_id,
        "experiment": spec.experiment,
        "seed": seed,
        "beta": 1.0,
        "expert": {"policy": POLICY_ID, "config": env["autopilot"]},
        "train_protocol": {
            key: value for key, value in spec.train.params.items() if key != "manifest"
        },
        "library": {
            **hashes,
            "suite": manifest.suite_id,
            "version": manifest.version,
            "generator_version": manifest.generator_version,
            "frozen": manifest.frozen,
        },
        "env": env,
        "wrappers": [ref.model_dump(mode="json") for ref in spec.env.wrappers],
        "observation": {
            "shape": list(codec.obs_shape),
            "frame_stack": codec.frame_stack,
            "encoding": codec.encoding,
            "frame_bytes": codec.frame_bytes,
        },
        "action_space": {"kind": kind, "size": size},
        "simulator": {
            "version": made_by["packages"]["carlabev"],
            "commit": commit,
            "source_sha256": simulator_fingerprint(),
        },
        "lab": {
            "commit": made_by["git"]["commit"],
            "diff_sha256": made_by["git"]["diff_sha256"],
        },
        "preliminary": not manifest.frozen or commit is None,
    }


def record(argv: list[str]) -> None:
    args = parse(argv)
    spec = _experiment(args)
    try:
        convert = autopilot_conversion(spec.env)
    except ValueError as error:
        raise SystemExit(f"{args.study}/{args.experiment}: {error}") from None
    manifest, hashes = _library(spec)
    seed = SEED_NAMESPACES[spec.seed_namespace].start
    episodes, scene_keys = _episodes(spec, args.episodes, seed)
    try:
        codec = FrameCodec(_spaces(spec), replay_frame_stack(spec.env))
        dataset = Dataset(
            args.out,
            _settings(spec, seed, manifest, hashes, codec),
            [episode.index for episode in episodes],
            args.shard_episodes,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    with dataset:
        _record(args, spec, episodes, dataset, codec, convert, scene_keys, seed)


def _record(
    args: argparse.Namespace,
    spec: RunSpec,
    episodes: list[Episode],
    dataset: Dataset,
    codec: FrameCodec,
    convert,
    scene_keys: dict[int, str],
    seed: int,
) -> None:
    if not (args.out / "provenance.json").is_file():
        write_provenance(args.out / "provenance.json", Path.cwd())

    console = Console(quiet=args.quiet)
    missing = set(dataset.missing())
    style.header(
        console,
        "CarlaBEV Data · Record",
        {
            "Dataset": str(args.out),
            "Scenes": f"{spec.study_id}/{spec.experiment}, train split",
            "Expert": f"{POLICY_ID} on {spec.env.action_profile_id}",
            "Episodes": f"{len(episodes):,} ({len(episodes) - len(missing):,} already "
            "recorded)",
            "Preliminary": "yes (library not frozen, or simulator commit unknown)"
            if dataset.settings["preliminary"]
            else "no",
        },
    )
    if missing:
        todo = [episode for episode in episodes if episode.index in missing]
        _play(args, spec, todo, dataset, codec, convert, scene_keys, seed, console)
    progress = dataset.update_manifest()
    console.print(
        f"  {progress['episodes']:,} episodes, {progress['transitions']:,} "
        f"transitions in {progress['shards']:,} shard(s)"
    )
    style.saved(console, [args.out])


def _play(
    args: argparse.Namespace,
    spec: RunSpec,
    episodes: list[Episode],
    dataset: Dataset,
    codec: FrameCodec,
    convert,
    scene_keys: dict[int, str],
    seed: int,
    console: Console,
) -> None:
    policy = AutopilotPolicy(convert)
    recorder = Recorder(dataset, codec, policy, write_episodes, scene_keys=scene_keys)
    envs = build_vector_env(
        spec.env,
        num_envs=min(args.num_envs, len(episodes)),
        seed=seed,
        evaluation=True,
        autopilot_info=True,
    )
    summary = RunningSummary()
    played = evaluate(
        policy,
        envs,
        episodes,
        run_id=f"{spec.study_id}/{spec.experiment}-{POLICY_ID}/seed_{seed}",
        seed=seed,
        checkpoint_step=0,
        observer=recorder.observe,
    )
    with closing(envs), style.progress(console) as bar:
        task = bar.add_task("record", total=len(episodes), stats="starting envs...")
        for record_ in played:
            recorder.finish(record_)
            summary.add(record_)
            success = summary.stats()["eval/success"]
            bar.update(task, advance=1, stats=f"expert success {success * 100:.0f}%")
    console.print(
        f"  Expert success {summary.stats()['eval/success'] * 100:.1f}% on the "
        f"{len(episodes):,} episodes just played (failures are kept, with their "
        "outcome)"
    )
