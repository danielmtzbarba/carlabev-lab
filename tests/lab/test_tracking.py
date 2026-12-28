import json
from pathlib import Path

import numpy as np
import pytest
import torch

from carlabev_lab.config.loader import load_studies
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import seed_everything, validate_seed

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def restore_torch():
    yield
    torch.use_deterministic_algorithms(False)


@pytest.mark.unit
def test_same_seed_gives_same_weights_and_order(restore_torch):
    def draw():
        rng = seed_everything(3, deterministic=True)
        return torch.nn.Linear(4, 4).weight.detach().clone(), rng.permutation(8)

    (w1, order1), (w2, order2) = draw(), draw()

    assert torch.equal(w1, w2)
    np.testing.assert_array_equal(order1, order2)


@pytest.mark.unit
def test_seed_namespaces_are_disjoint():
    assert validate_seed(29, "train") == 29
    with pytest.raises(ValueError):
        validate_seed(29, "tuning")


@pytest.mark.unit
def test_provenance_identifies_the_simulator_s_source_without_a_commit(monkeypatch):
    from carlabev_lab.tracking import provenance
    from carlabev_lab.tracking.fingerprint import simulator_fingerprint

    monkeypatch.setattr(provenance, "_source_commit", lambda package: None)
    made = provenance.collect_provenance(ROOT)
    assert made["carlabev_commit"] is None
    assert made["carlabev_source_sha256"] == simulator_fingerprint()
    assert len(made["carlabev_source_sha256"]) == 64


@pytest.mark.integration
def test_run_directory_records_provenance_and_is_never_reused(tmp_path):
    spec = load_studies(ROOT / "configs" / "studies")["high_risk"]["exp_1"]
    run = RunDirectory.for_run(tmp_path, spec, seed=2)

    run.create(spec, 2, repo=ROOT)

    manifest = json.loads(run.provenance.read_text())
    assert manifest["git"]["commit"]
    assert manifest["files"]["uv.lock"]
    assert manifest["packages"]["carlabev"] == "0.9.1"
    assert len(manifest["carlabev_commit"]) == 40
    with pytest.raises(FileExistsError):
        run.create(spec, 2, repo=ROOT)
