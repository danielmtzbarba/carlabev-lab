"""The tuning engine on synthetic learning curves, and one real tiny search."""

import warnings
from pathlib import Path

import optuna
import pytest
import yaml

from carlabev_lab.config.spec import TuningSpec
from carlabev_lab.tuning.engine import FINISHED, TrialRun, run_trials
from carlabev_lab.tuning.space import suggest
from carlabev_lab.tuning.study import open_study, study_name

ROOT = Path(__file__).resolve().parents[2]
FIRST = 10_000
State = optuna.trial.TrialState


def tuning(**changes) -> TuningSpec:
    base = {
        "trials": 20,
        "seeds_per_trial": 3,
        "budget": 1_000,
        "eval_every": 100,
        "space": {"quality": {"type": "float", "low": 0.0, "high": 1.0}},
        "pruner": {"kind": "median", "warmup_fraction": 0.2, "startup_trials": 5},
        "sampler": {"kind": "random", "seed": 0},
    }
    return TuningSpec.model_validate(base | changes)


class Curves:
    """Each seed's objective rises linearly to its trial's quality; counts the
    environment steps trained, which stop where a trial is pruned."""

    def __init__(self, spec: TuningSpec, *, invert=False, fail_trial=None):
        self.spec, self.invert, self.fail_trial = spec, invert, fail_trial
        self.steps = 0
        self.calls: list[tuple[int, int, bool]] = []

    def value(self, quality, step, seed):
        value = quality * step / self.spec.budget + 0.001 * (seed - FIRST)
        return 1.0 - value if self.invert else value

    def __call__(self, run: TrialRun) -> float:
        self.calls.append((run.trial, run.seed, run.report is not None))
        quality = run.params["quality"]
        for step in range(self.spec.eval_every, self.spec.budget, self.spec.eval_every):
            self.steps += self.spec.eval_every
            if run.report is not None:
                run.report(step, self.value(quality, step, run.seed))
        self.steps += self.spec.eval_every  # the last stretch up to the budget
        if run.trial == self.fail_trial:
            return float("nan")
        return self.value(quality, self.spec.budget, run.seed)


def study(tmp_path, spec, direction="maximize", worker=0, name="s/e:tuning"):
    return open_study(tmp_path / "t.journal", name, spec, direction, worker=worker)


@pytest.mark.unit
def test_suggest_draws_each_range_type_and_returns_the_choices_themselves():
    space = TuningSpec.model_validate(
        {
            "trials": 1,
            "budget": 100,
            "eval_every": 10,
            "space": {
                "lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
                "batch": {"type": "int", "low": 32, "high": 64},
                "mode": {"type": "categorical", "choices": ["clip", "normalize"]},
                "channels": {"type": "categorical", "choices": [[8, 16], [32, 64]]},
            },
        }
    ).space
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
    params = suggest(trial, space)
    assert 1e-5 <= params["lr"] <= 1e-2 and 32 <= params["batch"] <= 64
    assert params["mode"] in ("clip", "normalize")
    assert params["channels"] in ([8, 16], [32, 64])  # the list, not its index
    assert trial.params["channels"] in (0, 1)  # stored by index in the study


@pytest.mark.unit
def test_every_trial_trains_the_same_seeds_and_only_the_first_one_reports(tmp_path):
    spec = tuning(trials=4, pruner={"kind": "none"})
    curves = Curves(spec)
    s = study(tmp_path, spec)
    run_trials(s, spec, curves, first_seed=FIRST)

    assert {seed for _, seed, _ in curves.calls} == {10_000, 10_001, 10_002}
    for number in range(4):
        calls = [(seed, reports) for t, seed, reports in curves.calls if t == number]
        assert calls == [(10_000, True), (10_001, False), (10_002, False)]
    for trial in s.trials:
        assert trial.user_attrs["seeds"] == [10_000, 10_001, 10_002]
        values = trial.user_attrs["values"]
        assert trial.value == pytest.approx(sum(values) / 3)
        assert trial.user_attrs["params"] == {"quality": trial.params["quality"]}


@pytest.mark.unit
def test_reports_are_keyed_by_strictly_increasing_steps_without_warnings(tmp_path):
    spec = tuning(trials=6)
    s = study(tmp_path, spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_trials(s, spec, Curves(spec), first_seed=FIRST)
    assert not [w for w in caught if "report" in str(w.message).lower()]
    for trial in s.trials:
        steps = list(trial.intermediate_values)
        assert steps == sorted(steps) and len(set(steps)) == len(steps)
        assert all(step % spec.eval_every == 0 and step < spec.budget for step in steps)

    # The guard: a learner reporting the same step twice is a bug, not noise.
    def twice(run: TrialRun) -> float:
        if run.report is not None:
            run.report(100, 0.5)
            run.report(100, 0.5)
        return 0.5

    with pytest.raises(RuntimeError, match="steps must strictly increase"):
        run_trials(study(tmp_path, spec, name="other"), spec, twice, first_seed=FIRST)


@pytest.mark.unit
def test_the_pruner_stops_clearly_worse_trials_early_and_saves_compute(tmp_path):
    spec = tuning(trials=20)
    pruned_curves = Curves(spec)
    s = study(tmp_path, spec)
    run_trials(s, spec, pruned_curves, first_seed=FIRST)

    unpruned = tuning(trials=20, pruner={"kind": "none"})
    full_curves = Curves(unpruned)
    reference = study(tmp_path, unpruned, name="reference")
    run_trials(reference, unpruned, full_curves, first_seed=FIRST)

    quality = {t.number: t.params["quality"] for t in s.trials}
    # The same sampler seed proposes the same trials with or without pruning.
    assert quality == {t.number: t.params["quality"] for t in reference.trials}
    best = max(quality, key=quality.get)
    assert s.trials[best].state == State.COMPLETE  # the best trial survives
    assert s.best_trial.number == reference.best_trial.number == best
    for trial in s.trials[spec.pruner.startup_trials :]:
        if quality[trial.number] < 0.5 * quality[best]:  # clearly worse
            assert trial.state == State.PRUNED, trial.number
            assert max(trial.intermediate_values) <= spec.budget // 2
    assert all(
        t.state == State.COMPLETE for t in s.trials[: spec.pruner.startup_trials]
    )
    # Nothing is pruned during the warm-up (20% of the budget): the first
    # report that can prune is the evaluation at step 200.
    warmup = spec.pruner.warmup_fraction * spec.budget
    pruned = [t for t in s.trials if t.state == State.PRUNED]
    assert pruned and all(max(t.intermediate_values) >= warmup for t in pruned)
    # Spec benchmark: at least 30% fewer environment steps than without pruning.
    assert full_curves.steps == 20 * 3 * spec.budget
    assert pruned_curves.steps <= 0.7 * full_curves.steps


@pytest.mark.unit
def test_lower_is_better_objectives_are_minimised(tmp_path):
    spec = tuning(trials=8)
    s = study(tmp_path, spec, direction="minimize")
    run_trials(s, spec, Curves(spec, invert=True), first_seed=FIRST)
    quality = {t.number: t.params["quality"] for t in s.trials}
    assert s.best_trial.number == max(quality, key=quality.get)


@pytest.mark.unit
def test_a_study_refuses_to_mix_two_searches_but_may_grow(tmp_path):
    spec = tuning(trials=4)
    first = study(tmp_path, spec)
    assert first.user_attrs["search"]["budget"] == 1_000
    assert first.user_attrs["search"]["direction"] == "maximize"
    study(tmp_path, tuning(trials=40))  # more trials: the same search
    with pytest.raises(ValueError, match="differs in: budget, eval_every"):
        study(tmp_path, tuning(budget=2_000, eval_every=200))
    with pytest.raises(ValueError, match="differs in: direction"):
        study(tmp_path, spec, direction="minimize")


@pytest.mark.unit
def test_finished_trials_are_counted_over_workers(tmp_path):
    spec = tuning(trials=6, pruner={"kind": "none"})
    run_trials(
        study(tmp_path, spec, worker=0),
        spec,
        Curves(spec),
        first_seed=FIRST,
        max_trials=4,
    )
    second = study(tmp_path, spec, worker=1)
    run_trials(second, spec, Curves(spec), first_seed=FIRST)
    finished = [t for t in second.trials if t.state in FINISHED]
    assert len(finished) == 6
    run_trials(second, spec, Curves(spec), first_seed=FIRST)  # nothing left to do
    assert len(second.trials) == 6
    # Workers draw different parameters from their offset sampler seeds.
    assert second.trials[0].params != second.trials[4].params


@pytest.mark.unit
def test_a_seed_without_a_final_objective_fails_its_trial_only(tmp_path):
    spec = tuning(trials=4, pruner={"kind": "none"})
    s = study(tmp_path, spec)
    run_trials(s, spec, Curves(spec, fail_trial=1), first_seed=FIRST)
    states = [t.state for t in s.trials]
    assert states[1] == State.FAIL
    assert states.count(State.COMPLETE) == 4  # failed trials do not count


@pytest.mark.unit
def test_study_names_are_apart_from_training_runs():
    assert study_name("ablation", "exp_1") == "ablation/exp_1:tuning"


@pytest.mark.integration
@pytest.mark.envdep
def test_a_tiny_search_trains_real_trials_on_the_simulator(tmp_path, monkeypatch):
    from carlabev_lab.cli.tune import trial_trainer
    from carlabev_lab.config.loader import load_study

    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    source = ROOT / "configs" / "studies" / "navigation_difficulty.yaml"
    document = yaml.safe_load(source.read_text())
    document["study_id"] = "search"
    document["base"]["seed_namespace"] = "tuning"
    document["base"]["env"]["max_episode_duration_s"] = 1
    document["base"]["algorithm"] = {
        "name": "ppo",
        "params": {"num_steps": 32, "channels": [8, 16, 16], "fc_size": 32},
    }
    document["base"]["tuning"] = {
        "trials": 2,
        "seeds_per_trial": 2,
        "budget": 256,  # 4 rollouts of 2 envs x 32 steps
        "eval_every": 128,
        "eval_episodes": 2,
        "pruner": {"kind": "median", "warmup_fraction": 0.2, "startup_trials": 1},
        "space": {
            "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True}
        },
    }
    document["experiments"] = {"exp_1": {}}
    path = tmp_path / "search.yaml"
    path.write_text(yaml.safe_dump(document))
    spec = load_study(path)["exp_1"]

    # A pruned seed stops real training cleanly: no final checkpoint, logs kept.
    def prune_now(step, value):
        raise optuna.TrialPruned(f"pruned at step {step}")

    pruned_seed = trial_trainer(
        spec, runs=tmp_path / "pruned", num_envs=2, eval_envs=1, device="cpu"
    )
    with pytest.raises(optuna.TrialPruned, match="pruned at step 128"):
        pruned_seed(TrialRun(7, {"learning_rate": 3e-4}, FIRST, prune_now))
    stopped = tmp_path / "pruned" / "search" / "exp_1" / "trial_0007" / "seed_10000"
    assert not (stopped / "checkpoints" / "final.pt").exists()
    assert (stopped / "metrics.jsonl").is_file() and (stopped / "tensorboard").is_dir()

    s = open_study(
        tmp_path / "tuning.journal", "search/exp_1:tuning", spec.tuning, "maximize"
    )
    train_seed = trial_trainer(
        spec, runs=tmp_path / "runs", num_envs=2, eval_envs=1, device="cpu"
    )
    run_trials(s, spec.tuning, train_seed, first_seed=FIRST)

    assert len([t for t in s.trials if t.state in FINISHED]) == 2
    first = s.trials[0]
    assert first.state == State.COMPLETE and list(first.intermediate_values) == [128]
    for seed in (10_000, 10_001):
        run = tmp_path / "runs" / "search" / "exp_1" / "trial_0000" / f"seed_{seed}"
        config = yaml.safe_load((run / "config.yaml").read_text())
        assert config["trial"] == 0 and config["tuned"] == first.user_attrs["params"]
        assert config["spec"]["algorithm"]["params"]["total_timesteps"] == 256
        assert config["checkpoint_every"] == 256
        assert (run / "checkpoints" / "final.pt").is_file()
