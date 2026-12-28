"""A smaller evaluation must still cover every profile of a library split."""

from collections import Counter
from pathlib import Path

import pytest

from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import (
    ManifestEntry,
    SceneManifest,
    SuiteEnvSpec,
    load_manifest,
    load_suite,
    plan_suite,
    save_manifest,
)
from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.data.scenes import merge_manifests
from carlabev_lab.evaluation.episodes import episode_list

ROOT = Path(__file__).resolve().parents[2]
SUITE = load_suite(ROOT / "configs" / "suites" / "navigation_v2.yaml")
PROFILES = [profile.id for profile in SUITE.profiles]


def shard(planned) -> SceneManifest:
    entries = [
        ManifestEntry(
            index=item.episode_index,
            scene_key=f"{item.profile.id}-{item.episode_index}",
            profile=item.profile.id,
            family=item.profile.family,
            variant=item.profile.variant,
            scene_seed=item.scene_seed,
            route_seed=item.route_seed,
            traffic_seed=item.traffic_seed,
            scenario_seed=item.scenario_seed,
            options={
                "scene_profile_id": item.profile.id,
                "scene_seed": item.scene_seed,
            },
        )
        for item in planned
    ]
    return SceneManifest(
        suite_id=SUITE.suite_id,
        version=SUITE.version,
        carlabev_version="test",
        generator_version="test",
        env=SuiteEnvSpec(),
        splits={"tuning": entries},
    )


@pytest.fixture(params=["single build", "sharded build"])
def protocol(request, tmp_path):
    def planned(index=0, count=1):
        return plan_suite(SUITE, splits=["tuning"], shard_index=index, num_shards=count)

    if request.param == "single build":
        manifest = shard(planned())
    else:
        manifest = merge_manifests([shard(planned(i, 3)) for i in range(3)])
    path = save_manifest(manifest, tmp_path / "library.manifest.json")
    return ProtocolRef(
        name="library", params={"manifest": str(path), "split": "tuning"}
    )


@pytest.mark.unit
@pytest.mark.parametrize("count", [4, 8, 50, 52, 199, 200, 250, 1000])
def test_a_count_is_spread_evenly_over_profiles(protocol, count):
    episodes = episode_list([protocol], count=count)
    played = Counter(episode.scenario for episode in episodes)
    assert len(episodes) == count
    assert set(played) == set(PROFILES)
    assert max(played.values()) - min(played.values()) <= 1


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 7, 50, 52, 200])
def test_a_subset_plays_the_same_episodes_as_the_full_evaluation(protocol, count):
    full = {e.index: e for e in episode_list([protocol], count=None)}
    subset = episode_list([protocol], count=count)
    assert all(full[episode.index] == episode for episode in subset)
    assert len({episode.index for episode in subset}) == count


@pytest.mark.unit
def test_smaller_counts_are_contained_in_larger_ones(protocol):
    def indices(count):
        return {episode.index for episode in episode_list([protocol], count=count)}

    assert indices(8) <= indices(50) <= indices(52) <= indices(200)


@pytest.mark.unit
def test_every_tuning_objective_weighs_the_profiles_equally(protocol):
    for spec in load_studies(ROOT / "configs" / "studies")["baseline_tuning"].values():
        episodes = episode_list([protocol], count=spec.tuning.eval_episodes)
        played = Counter(episode.scenario for episode in episodes)
        assert set(played) == set(PROFILES) and len(set(played.values())) == 1


@pytest.mark.unit
def test_the_replay_check_samples_every_profile(protocol, monkeypatch):
    from carlabev_lab.config.scenes import load_manifest
    from carlabev_lab.envs import scene_builder

    manifest = load_manifest(Path(protocol.params["manifest"]))
    key_of = {e.scene_seed: e for e in manifest.splits["tuning"]}
    replayed = []

    class Simulator:
        def __init__(self, cfg):
            pass

        def reset(self, options):
            entry = key_of[options["scene_seed"]]
            replayed.append(entry.profile)
            return None, {"scene_cache": {"hit": True, "scene_key": entry.scene_key}}

        def close(self):
            pass

    monkeypatch.setattr(scene_builder, "CarlaBEV", Simulator)
    scene_builder.verify_strict_replay(Path("unused.db"), manifest, sample_size=5)
    assert set(replayed) == set(PROFILES)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("order", "count"),
    [("shuffled", 200), ("shuffled", 450), ("sequential", 450)],
)
def test_an_episode_s_variant_is_the_drawn_scene_s(protocol, tmp_path, order, count):
    manifest = load_manifest(Path(protocol.params["manifest"]))
    entries = [
        entry.model_copy(update={"variant": entry.profile})
        for entry in manifest.splits["tuning"]
    ]
    labelled = save_manifest(
        manifest.model_copy(update={"splits": {"tuning": entries}}),
        tmp_path / "labelled.manifest.json",
    )
    ref = ProtocolRef(
        name="library",
        params={"manifest": str(labelled), "split": "tuning", "order": order},
    )
    episodes = episode_list([ref], count=count)
    assert [e.variant for e in episodes] == [e.scenario for e in episodes]
