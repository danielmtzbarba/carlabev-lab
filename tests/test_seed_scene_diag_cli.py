from __future__ import annotations

import argparse
from pathlib import Path

import CarlaBEV
import pytest


@pytest.fixture(scope="module")
def seed_scenes():
    simulator_root = Path(CarlaBEV.__file__).resolve().parents[1]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("CARLABEV_REPO", str(simulator_root))
        monkeypatch.syspath_prepend(str(simulator_root))
        from src.carlabev_lab.diagnostics import seed_scenes

    return seed_scenes


def test_first_n_primes_generates_expected_sequence(seed_scenes):
    assert seed_scenes._first_n_primes(10) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


def test_resolve_seeds_prefers_prime_generation_when_requested(seed_scenes):
    args = argparse.Namespace(seeds=None, prime_seeds_count=5, prime_seeds_start=10)
    assert seed_scenes._resolve_seeds(args) == [11, 13, 17, 19, 23]


def test_resolve_seeds_rejects_mixed_seed_sources(seed_scenes):
    args = argparse.Namespace(seeds=[2, 3], prime_seeds_count=2, prime_seeds_start=2)
    with pytest.raises(ValueError):
        seed_scenes._resolve_seeds(args)


def test_resolve_route_profile_mix_parses_weights(seed_scenes):
    args = argparse.Namespace(route_profile_mix=["mostly_straight=0.4", "single_left=0.6"])
    assert seed_scenes._resolve_route_profile_mix(args) == {
        "mostly_straight": 0.4,
        "single_left": 0.6,
    }


def test_resolve_intersection_required_rejects_conflict(seed_scenes):
    args = argparse.Namespace(intersection_required=True, intersection_forbidden=True)
    with pytest.raises(ValueError):
        seed_scenes._resolve_intersection_required(args)


def test_default_ego_route_graph_is_full_vehicle(seed_scenes):
    args = seed_scenes._build_parser().parse_args(["analyze"])
    assert args.ego_route_graph == "full_vehicle"
