# CarlaBEV Lab

A Python lab for training and evaluating driving policies in [CarlaBEV](https://github.com/danielmtzbarba/carlabev-env). Studies are YAML files that define observations, actions, the algorithm, and the scenarios used for training and evaluation.

<img src="docs/medium_scene_representative_rgb.png" alt="Bird’s-eye view of a representative Town01 scene" width="320">

*Town01 scene used for the lab’s observation comparisons.*

## Install

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The lockfile installs [CarlaBEV 0.9.1](https://pypi.org/project/carlabev/0.9.1/) from PyPI. Run commands from the repository root, where `assets/scenes/` is.

```bash
uv sync --locked
uv run --locked drl --help
```

## Studies

Each file in `configs/studies/` has a `base` run specification and a set of experiments that override it.

| Study | Purpose |
| --- | --- |
| `navigation` | Route following in procedurally generated Town01 scenes. |
| `high_risk` | Authored pedestrian crossings, lead vehicle braking, and red light violations. |
| `navigation_difficulty` | Traffic difficulty settings. |
| `navigation_medium_*` | Observations at medium difficulty: field of view anchors, semantic channels, temporal fusion. |

```bash
uv run --locked drl config list
uv run --locked drl config show navigation exp_1
uv run --locked drl config validate
```

## Train, evaluate, report

```bash
uv run --locked drl train navigation exp_1 --seed 0 --num-envs 14
uv run --locked drl train navigation exp_1 --seed 0 --resume
uv run --locked drl eval runs/navigation/exp_1/seed_0 --episodes 1000 --name test
uv run --locked drl report aggregate --runs runs --name eval
```

- `--set KEY=VALUE` changes any field of the run specification, for example `--set algorithm.params.learning_rate=1e-4`. It needs `--name`, which is added to the run folder.
- On CPU a resumed run reproduces an uninterrupted one exactly; this is not yet checked on GPU. Saving a checkpoint ends the episodes in progress, so `--checkpoint-every` is part of the run.
- Training seeds are 0 to 9999. Evaluation uses a fixed episode list that does not depend on the training seed or the number of environments.
- `drl eval --suite STUDY/EXPERIMENT` evaluates a policy on the episodes of another experiment.
- `drl report aggregate` writes means and interquartile means with bootstrap intervals across seeds to `results/summary.csv`. `--compare A B` adds the probability that group A beats group B.

`infra/slurm/train_array.sh` submits experiments and seeds as a job array.

The other commands listed by `drl --help` are not implemented yet, hyperparameter search among them. PPO is the only algorithm.

## Layout and outputs

`src/carlabev_lab/` is layered, and `tests/lab/test_architecture.py` enforces the imports between layers.

| Package | Contents |
| --- | --- |
| `core` | Interfaces and records |
| `config` | Study loading and validation |
| `envs` | Environment factory, reset protocols; the only package that imports CarlaBEV |
| `models`, `algorithms`, `policies` | Networks, PPO, inference |
| `training`, `evaluation`, `metrics` | Runner and callbacks, fixed-list evaluation, aggregation |
| `tracking`, `cli` | Run folders, seeds, logs; commands |

A run folder `runs/<study>/<experiment>/seed_<seed>/` holds `config.yaml`, `provenance.json`, `metrics.jsonl`, `tensorboard/`, `checkpoints/` and `episodes/*.csv`, with one row per episode.

`result-studies/carlabev-0.1.0/` holds Optuna databases from an earlier simulator version. The code that reads them is at the `legacy-final` tag.

## Development

```bash
uv run --locked pytest
uv run --locked ruff check .
```

## License

CarlaBEV Lab is licensed under the [Apache License 2.0](LICENSE).
