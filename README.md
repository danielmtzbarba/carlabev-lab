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
uv run --locked drl report aggregate --runs runs --name eval --compare navigation/exp_1 navigation/exp_2
uv run --locked drl report tables --runs runs --name eval
```

- `--set KEY=VALUE` changes any field of the run specification, for example `--set algorithm.params.learning_rate=1e-4`. It needs `--name`, which is added to the run folder.
- On CPU a resumed run reproduces an uninterrupted one exactly; this is not yet checked on GPU. Saving a checkpoint ends the episodes in progress, so `--checkpoint-every` is part of the run.
- Training seeds are 0 to 9999. Evaluation uses a fixed episode list that does not depend on the training seed or the number of environments.
- `drl eval --suite STUDY/EXPERIMENT` evaluates a policy on the episodes of another experiment.
- `drl report aggregate` writes, per group (`study/experiment`) and metric, the mean ± std across seeds and the interquartile mean (IQM) with a 95% stratified bootstrap interval to `results/summary.csv`. `--task-key` sets the strata (default `suite,family,profile,variant`), `--metrics` selects metrics, `--reps` and `--seed` set the bootstrap. `--compare A B` adds the probability that A is better than B on every selected metric (`results/summary_compare.csv`); for metrics where lower is better it is computed on negated scores, so it always reads "A is better". Both groups must have results on the same strata.
- `drl report tables` writes one row per family and trigger mode with an unweighted family mean (`results/tables/families.csv`) and, for families evaluated in both trigger modes, reactive minus non-reactive differences paired by training seed with a 95% interval (`results/tables/variants.csv`). A group that cannot be paired is skipped with a warning.
- `--external GROUP=PATH` (both report commands, repeatable, globs allowed) adds episode records produced outside the lab, for example by a CARLA harness. Each JSONL line holds the run identity, a `source`, one episode's `episode_info` as the simulator defines it, and optional flat `extra` columns; see `src/carlabev_lab/evaluation/external.py`. Metrics are validated against the simulator's contracts and scored exactly like the lab's own episodes.
- Episodes whose route has no length are kept in the episode file with `invalid_reason` set, left out of every metric, and counted (`invalid_episodes`). `drl scene verify` and `freeze` reject such scenes.

`infra/slurm/train_array.sh` submits experiments and seeds as a job array.

## Metrics

The lab reports what the simulator reports: every value comes from the simulator's episode metrics (`episode_info["metrics"]`, schema 1), and the lab only combines them.

| Metric | Definition |
| --- | --- |
| `success` | The route is completed with zero infractions of any type (Bench2Drive). |
| `route_completed` | The episode ends with `termination == "success"`. |
| `infraction_free` | No infraction event of any type, whether or not the route was completed. |
| `collision`, `timeout`, `off_road`, `out_of_bounds` | Rate of each termination cause (`timeout` is `max_actions`). |
| `route_completion` | The simulator's route completion. |
| `driving_score` | Route completion times infraction penalties (below). |
| `comfortable` | Every nuPlan comfort threshold holds on the simulator's per-episode extrema (`metrics/comfort.py`, table `nuplan_comfort_v1`). |
| `collisions_per_km` and by type | Collisions over distance driven, summed over a run's episodes; undefined for a run that drove no distance. |

Driving Score: `DS = RC × Π coefficient^count`, where route completion `RC = max(0, (route_progress_m − distance_offroad_m) / route_length_m)`, so only a run that completes its route without leaving the road has `RC = 1`. Coefficient tables are versioned and every summary records the one used:

| Table | Pedestrian | Vehicle | Layout | Red light | Route deviation | Sustained off-road |
| --- | --- | --- | --- | --- | --- | --- |
| `penalties_v1` | 0.50 | 0.60 | 0.65 | 0.70 | — | — |
| `penalties_v2` (default) | 0.50 | 0.60 | 0.65 | 0.70 | 0.70 | 0.70 |

An infraction type a table does not list is an error. Statistics follow rliable (IQM, stratified bootstrap percentile intervals, probability of improvement) and are computed with a vectorised bootstrap seeded per call, so results do not depend on other code using NumPy's global random state; tests compare them with `rliable==1.2.0`.

## Scene libraries

Suites live in `configs/suites/` (e.g. `navigation_v1`) with disjoint `train`, `tuning` and `eval` splits:

```bash
uv run --locked drl scene build --suite navigation_v1 --shards 4 --out libs/navigation_v1.db
uv run --locked drl scene verify --library libs/navigation_v1.db --content-check --replay-sample 5
uv run --locked drl scene freeze --library libs/navigation_v1.db
```

For multi-node/Slurm builds, pass `--shards N --shard-index I` per job and combine shards with `drl scene merge --out libs/navigation_v1.db --inputs 'libs/shard_*.db'`. Library-backed studies use `name: library` protocols with `env.scene_library.enabled: true`, `read_only: true`, and `require_hit: true`.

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

A run folder `runs/<study>/<experiment>/seed_<seed>/` holds `config.yaml`, `provenance.json`, `metrics.jsonl`, `tensorboard/`, `checkpoints/` and `episodes/` (`train.jsonl` for streaming training episodes and `eval*.parquet` for evaluated episodes, one row per episode). Evaluated-episode files have the required columns listed in `EPISODE_COLUMNS` (`src/carlabev_lab/evaluation/storage.py`) plus prefixed groups: `infraction/` (counts by type), `comfort/`, `ttc/`, `hazard/`, `seeds/` and, for external records, `extra/`. CSV works as well as Parquet.

## Validation suite

Run end-to-end checks (simulator benchmark/replay, scene-library build/merge/freeze/cache hits, sync vs. async vector equivalence & throughput, deterministic GPU kill-and-resume with log truncation, fixed-list Parquet/rliable eval invariance, and PPO math + driving PoC across `clip` and `normalize` reward modes):

```bash
uv run --locked drl validate --checks all --steps 1000000 --reward-modes clip normalize --num-envs 14
```

`infra/slurm/validate_poc.sh` provides both an interactive `srun` command and a batch Slurm submission script.

`result-studies/carlabev-0.1.0/` holds Optuna databases from an earlier simulator version. The code that reads them is at the `legacy-final` tag.

## Observation pipeline and wrapper hooks

`build_vector_env` builds each slot with `CarlaBEV.envs.make_carlabev_env`, appends any configured `env.wrappers` in order, and wraps the slot with `SlotOptions` so a single vector reset accepts per-slot options. Set `env.vector: async` in a study YAML (or `--set env.vector=async`) to use `AsyncVectorEnv` instead of `SyncVectorEnv` (both run with autoreset disabled).

```yaml
env:
  vector: sync
  wrappers:
    - target: my_package.wrappers:MyObservationWrapper
      params:
        scale: 1.0
```

Channel counts emitted by the simulator at `frame_stack=4` and `obs_size=[96, 96]` (the encoder sizes its linear layer from `observation_space.shape` and fixes input scaling from `observation_space.high` at construction):

| `obs_mode` | `semantic_mask_ch` | `temporal_fusion_mode` | Shape (`C, H, W`) | Dtype / range |
| --- | --- | --- | --- | --- |
| `bev_rgb` | — | `stack` | `(4, 96, 96)` | `uint8` `[0, 255]` |
| `bev_semantic` | `binary` | `stack` | `(4, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `2-class` | `stack` | `(8, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `4-class` | `stack` | `(16, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `5-class` | `stack` | `(20, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `stack` | `(24, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `7-class` | `stack` | `(28, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `vehicle_temporal` | `(8, 96, 96)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `vehicle_weighted` | `(6, 96, 96)` | `float32` `[0, 1]` |

## Development

```bash
uv run --locked pytest
uv run --locked ruff check .
```

## License

CarlaBEV Lab is licensed under the [Apache License 2.0](LICENSE).
