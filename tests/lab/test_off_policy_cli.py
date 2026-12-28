from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.core.algorithm import REPLAY_STATE_KEY, TrainContext
from carlabev_lab.policies.categorical import CategoricalPolicy
from carlabev_lab.policies.checkpoint import load_policy
from carlabev_lab.policies.greedy import GreedyPolicy
from carlabev_lab.policies.squashed import SquashedGaussianPolicy
from carlabev_lab.training.callbacks import Checkpoint
from test_dqn import Bandit, Protocol, one_torch_thread  # noqa: F401 (autouse fixture)
from test_sac import ContinuousBandit

ROOT = Path(__file__).resolve().parents[2]
SMALL = dict(
    total_timesteps=4 * 20,
    buffer_frames=4 * 50,
    batch_size=8,
    learning_starts=16,
    train_every_env_steps=4,
    steps_per_iteration=10,
    channels=[4, 8, 8],
    fc_size=16,
)


@pytest.mark.unit
def test_every_learner_is_registered_with_the_action_spaces_it_supports():
    assert {
        name: ALGORITHMS.get(name).action_spaces for name in ALGORITHMS.names()
    } == {
        "bc": ("discrete",),
        "dqn": ("discrete",),
        "ppo": ("discrete", "continuous"),
        "sac": ("continuous",),
        "sac_discrete": ("discrete",),
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("algorithm", "profile", "needs"),
    [
        ("dqn", "continuous_gsb_v1", "discrete"),
        ("sac_discrete", "continuous_gsb_v1", "discrete"),
        ("sac", "discrete30_v1", "continuous"),
    ],
)
def test_config_check_refuses_a_learner_on_the_wrong_action_space(
    algorithm, profile, needs
):
    from carlabev_lab.cli.config_commands import check
    from carlabev_lab.config.loader import load_studies

    spec = load_studies(ROOT / "configs" / "studies")["off_policy_baselines"]["dqn"]
    wrong = spec.model_copy(
        update={
            "env": spec.env.model_copy(update={"action_profile_id": profile}),
            "algorithm": spec.algorithm.model_copy(update={"name": algorithm}),
        }
    )
    with pytest.raises(ValueError, match=f"{algorithm} needs a {needs} action space"):
        check(wrong)


@pytest.mark.unit
def test_the_baseline_study_pairs_each_learner_with_its_action_space():
    from carlabev_lab.cli.config_commands import check
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.actions import final_action_space

    study = load_studies(ROOT / "configs" / "studies")["off_policy_baselines"]
    spaces = {name: final_action_space(spec.env) for name, spec in study.items()}
    assert spaces == {
        "dqn": ("discrete", 30),
        "sac_discrete": ("discrete", 30),
        "sac": ("continuous", 2),
    }
    assert all(spec.algorithm.name == name for name, spec in study.items())
    assert all(spec.seed_namespace == "train" for spec in study.values())
    for spec in study.values():
        check(spec)


@pytest.mark.unit
def test_the_checkpoint_interval_is_the_learners_unless_set_and_kept_on_resume():
    from carlabev_lab.cli.train import checkpoint_interval

    ppo, dqn = ALGORITHMS.get("ppo"), ALGORITHMS.get("dqn")
    assert checkpoint_interval(None, None, ppo) == 100_000
    assert checkpoint_interval(None, None, dqn) == 250_000
    assert checkpoint_interval(50_000, None, dqn) == 50_000
    # Resuming keeps the recorded interval and refuses another one.
    assert checkpoint_interval(None, {"checkpoint_every": 200_000}, dqn) == 200_000
    assert checkpoint_interval(200_000, {"checkpoint_every": 200_000}, dqn) == 200_000
    with pytest.raises(SystemExit, match="would change it"):
        checkpoint_interval(100_000, {"checkpoint_every": 200_000}, dqn)
    # Runs created before the interval was recorded resume as before.
    assert checkpoint_interval(None, {"num_envs": 14}, ppo) == 100_000


def checkpoints(tmp_path, name, envs):
    cls = ALGORITHMS.get(name)
    extra = {"hidden": 16} if name.startswith("sac") else {}
    context = TrainContext(
        np.random.default_rng(0), "cpu", envs=envs, protocol=Protocol(envs.num_envs)
    )
    learner = cls(cls.Params(**SMALL, **extra), context)
    while not learner.finished:
        learner.step()
    Checkpoint(tmp_path, every=10**9).on_end(learner)
    return learner


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "envs", "policy_class"),
    [
        ("dqn", Bandit, GreedyPolicy),
        ("sac_discrete", Bandit, CategoricalPolicy),
        ("sac", ContinuousBandit, SquashedGaussianPolicy),
    ],
)
def test_load_policy_builds_each_learners_policy_from_its_checkpoint(
    tmp_path, name, envs, policy_class
):
    learner = checkpoints(tmp_path, name, envs())
    obs = learner.envs.obs()
    for file in ("final.pt", "last.pt"):  # last.pt also carries the replay
        policy, step = load_policy(tmp_path / file, device="cpu")
        assert isinstance(policy, policy_class) and policy.mode == "deterministic"
        assert step == learner.global_step
        assert np.array_equal(policy.act(obs, {}), learner.policy().act(obs, {}))
    if name == "dqn":
        with pytest.raises(ValueError, match="no stochastic policy"):
            load_policy(tmp_path / "final.pt", device="cpu", deterministic=False)
    else:
        policy, _ = load_policy(
            tmp_path / "final.pt", device="cpu", deterministic=False
        )
        assert policy.mode == "stochastic"


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("name", ["dqn", "sac", "sac_discrete"])
def test_train_resume_and_eval_through_the_cli(monkeypatch, tmp_path, name):
    from carlabev_lab.cli import evaluate, train
    from carlabev_lab.evaluation.storage import read_episodes

    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    studies = ["--studies", str(ROOT / "configs" / "studies")]
    params = {**SMALL, "total_timesteps": 2 * 32, "buffer_frames": 2 * 40}
    params |= {"learning_starts": 2 * 8, "steps_per_iteration": 8}
    if name.startswith("sac"):
        params["hidden"] = 16
    settings = [
        f"--set=algorithm.name={name}",
        f"--set=algorithm.params={yaml.safe_dump(params, default_flow_style=True).strip()}",
        "--set=env.max_episode_duration_s=1",
    ]
    if name == "sac":
        settings += [
            "--set=env.action_profile_id=continuous_gsb_v1",
            "--set=env.wrappers=[{target: 'carlabev_lab.envs.actions:Continuous2D'}]",
        ]
    experiment = ["navigation_difficulty", "exp_3", "--name", name, "--device", "cpu"]
    size = ["--num-envs", "2", "--eval-envs", "1", "--eval-episodes", "2"]
    train.main(experiment + size + settings + ["--checkpoint-every", "32"] + studies)

    run = tmp_path / "runs" / "navigation_difficulty" / f"exp_3-{name}" / "seed_0"
    last = torch.load(run / "checkpoints" / "last.pt", weights_only=False)
    final = torch.load(run / "checkpoints" / "final.pt", weights_only=False)
    assert last["algorithm"] == final["algorithm"] == name
    assert REPLAY_STATE_KEY in last and REPLAY_STATE_KEY not in final
    assert last["global_step"] == 64
    assert len(read_episodes(run / "episodes" / "eval.parquet")) == 2

    assert yaml.safe_load((run / "config.yaml").read_text())["checkpoint_every"] == 32
    with pytest.raises(SystemExit, match="checkpoints every 32 steps"):
        train.main(
            experiment + size + studies + ["--resume", "--checkpoint-every", "64"]
        )
    (run / "checkpoints" / "final.pt").unlink()  # killed in its final evaluation
    train.main(experiment + size + studies + ["--resume"])  # restores the replay
    evaluate.main(
        [str(run), "--episodes", "2", "--num-envs", "1", "--device", "cpu"]
        + ["--name", "again"]
        + studies
    )
    rows = read_episodes(run / "episodes" / "again.parquet")
    assert len(rows) == 2 and rows["policy_id"].str.endswith("final.pt").all()
