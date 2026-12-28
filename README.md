# CarlaBEV Lab

A Python lab for training and evaluating driving policies in [CarlaBEV](https://github.com/danielmtzbarba/carlabev-env). Studies are YAML files that define observations, actions, the algorithm, and the scenarios used for training and evaluation.

<img src="docs/medium_scene_representative_rgb.png" alt="Bird’s-eye view of a representative Town01 scene" width="320">

*Town01 scene used for the lab’s observation comparisons.*

## Install

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The lockfile pins CarlaBEV to a Git revision of [carlabev-env](https://github.com/danielmtzbarba/carlabev-env) with Town01 traffic lights. Run commands from the repository root, where `assets/scenes/` is.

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
| `action_trainer_ablation` | Action spaces crossed with PPO trainer settings, on tuning seeds and the scene library's tuning split (see [Action spaces and seeds](#action-spaces-and-seeds)). |
| `off_policy_baselines` | DQN, SAC-Discrete and SAC on the navigation library (see [Off-policy learners](#off-policy-learners)). |
| `baseline_tuning` | Hyperparameter search for PPO and the off-policy learners on tuning seeds and the tuning split (see [Hyperparameter tuning](#hyperparameter-tuning)). |
| `bc_baseline` | Behaviour cloning of the rule-based expert, with proof-of-concept placeholders (see [Behaviour cloning](#behaviour-cloning)). |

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
- `algorithm.params.total_timesteps` must be a multiple of the steps a learner advances by between budget checks (PPO: `num_envs × num_steps`, 14 × 256 = 3,584 by default; off-policy learners: `num_envs`), so every learner given the same budget trains for exactly that many steps. `drl train` refuses other values and names the nearest valid ones. The default, 4,999,680 = 1,395 × 3,584, is valid with 1, 2, 7 or 14 environments.
- On CPU a resumed run reproduces an uninterrupted one exactly; on a GPU this needs `--deterministic`, and `drl validate` checks it there. Saving a checkpoint ends the episodes in progress, so the checkpoint interval is part of the run: it defaults to the learner's (PPO every 100,000 steps, off-policy learners every 250,000), is recorded in the run's `config.yaml`, and `--resume` keeps it (a different `--checkpoint-every` is refused).
- `--resume` continues a run from its last checkpoint, or from step 0 if it has none yet:
  - it keeps the run's settings, `--deterministic` and evaluation options, and refuses other values (`--set` included); `--eval-envs` may change, and the number of training envs stays the run's;
  - a finished run is left as it is, with exit status 0, so a job array can be resubmitted whole. `drl eval --name NAME` evaluates it again, into another file.
- Training seeds are 0 to 9999. Evaluation uses a fixed episode list that does not depend on the training seed or the number of environments.
- An episode count smaller than a library split is spread evenly over its profiles (use a multiple of their number for equal weights); each episode is the one the full evaluation plays.
- `drl eval policy STUDY EXPERIMENT --policy autopilot` evaluates a policy that has no checkpoint (see [Rule-based baseline](#rule-based-baseline)).
- `drl eval --suite STUDY/EXPERIMENT` evaluates a policy on the episodes of another experiment.
- `drl report aggregate` writes, per group (`study/experiment`) and metric, the mean ± std across seeds and the interquartile mean (IQM) with a 95% stratified bootstrap interval to `results/summary.csv`. `--task-key` sets the strata (default `suite,family,profile,variant`), `--metrics` selects metrics, `--reps` and `--seed` set the bootstrap. `--compare A B` adds the probability that A is better than B on every selected metric (`results/summary_compare.csv`); for metrics where lower is better it is computed on negated scores, so it always reads "A is better". Both groups must have results on the same strata.
- A learner with one seed gets its estimates without a std or an interval (`interval` is `none`), as does `--compare` against it: one seed says nothing about the spread over seeds.
- `drl report tables` writes one row per family and trigger mode with an unweighted family mean (`results/tables/families.csv`) and, for families evaluated in both trigger modes, reactive minus non-reactive differences paired by training seed with a 95% interval (`results/tables/variants.csv`). A group that cannot be paired is skipped with a warning.
- `--external GROUP=PATH` (both report commands, repeatable, globs allowed) adds episode records produced outside the lab, for example by a CARLA harness. Each JSONL line holds the run identity, a `source`, one episode's `episode_info` as the simulator defines it, and optional flat `extra` columns; see `src/carlabev_lab/evaluation/external.py`. Metrics are validated against the simulator's contracts and scored exactly like the lab's own episodes.
- Episodes whose route has no length are kept in the episode file with `invalid_reason` set, left out of every metric, and counted (`invalid_episodes`). `drl scene verify` and `freeze` reject such scenes.

`infra/slurm/train_array.sh` submits experiments and seeds as a job array.

## Rule-based baseline

The simulator's autopilot reads simulator state, so it is a reference, not an upper bound on what a learned policy can reach.

```bash
uv run --locked drl eval policy off_policy_baselines dqn --policy autopilot   # 30 actions
uv run --locked drl eval policy off_policy_baselines sac --policy autopilot   # 2D continuous
uv run --locked drl eval policy navigation exp_1 --policy autopilot --suite high_risk/exp_1 --name high_risk
```

- The experiment supplies the scenes, observations and action space; no model is loaded.
- The autopilot runs in each of the simulator's action profiles and, converted exactly, on `Continuous2D`. Other action wrappers, such as `DiscreteSubset`, are refused because the simulator does not know those action spaces.
- Results go to `runs/<study>/<experiment>-autopilot/seed_<seed>/episodes/<name>.parquet` in the format of `drl eval`. The seed is the first of the study's namespace and only names the run. Evaluating again with another `--name` adds a file to the same run.
- A rule-based run has no training seeds, so `drl report aggregate` and `drl report tables` give it the mean with a 95% interval over episodes, and their `uncertainty` column says `episodes` (`seeds` for everything else):
  - rates (success, collision, ...) get Wilson intervals, which are not empty when every episode has the same outcome;
  - reactive minus non-reactive differences of rates get Newcombe intervals, unpaired;
  - Driving Score, route completion and collisions per km get a bootstrap of episodes within profile and variant, and no interval when nothing varies;
  - `--compare` has no such treatment: against a single rule-based run its interval reflects only the other group's seeds, and it has none if that group has fewer than two.
- `--suite`, `--library`, `--episodes`, `--num-envs`, `--vector`, `--format` and `--quiet` work as for `drl eval`.

## Demonstrations

```bash
uv run --locked drl data record off_policy_baselines dqn --out datasets/demo --episodes 200
```

`drl data record` lets the autopilot drive an experiment's training scenes and stores what it saw and did. Only the library's `train` split is played; the tuning and eval splits are never reset.

- Without `--episodes`, every scene of the given library's train split is played once. Fewer are spread evenly over its profiles. The experiment's `vary` and `profiles` apply; without `vary`, more episodes than scenes are refused, as they would be exact copies.
- The autopilot's failed episodes are kept, with their outcome.
- Rerunning the same command resumes, also after a kill: only missing shards are played. A second process on the same folder is refused. The files depend neither on `--num-envs` nor on `--vector`.
- A folder never mixes two recordings: another library, configuration, episode count, lab commit or simulator source is refused. The simulator's source is hashed, so an edited editable install is noticed. Change any of them and record into a new folder.
- `preliminary: true` in the manifest marks a dataset from a library that is not frozen or a simulator whose commit is unknown.

| File | Contents |
| --- | --- |
| `manifest.json` | `settings` that define the dataset, and `progress` |
| `provenance.json` | Versions and machine of the first recording process |
| `shards/NNNNN/steps.npz` | Per decision: newest frame (encoded as in the replay), `episode`, `step`, `executed_action`, `expert_action`, `beta`, `expert_action_continuous`, `expert_constraint` |
| `shards/NNNNN/episodes.parquet` | One row per episode, in the format of `drl eval` |

### Statistics

```bash
uv run --locked drl eval policy baseline_tuning dqn --policy autopilot   # optional reference
uv run --locked drl data stats datasets/demo --out results/demo \
    --reference runs/baseline_tuning/dqn-autopilot/seed_10000/episodes/eval.parquet
```

`drl data stats` reads a dataset without its frames and shows what follows. It also reads a recording in progress, with a warning: shards follow the library's order, so part of a recording holds only its first profiles and is not compared with `--reference`.

- episodes, decisions, hours and expert success (Wilson interval) per profile and variant;
- each autopilot constraint's share of decisions, and the share in which the expert's action also applies the brake (an active constraint often only limits the throttle);
- the action histogram, with the share of the most common action (what always playing it would score);
- both shares over all and over successful episodes only, as training may use either;
- with `--reference`, expert success minus its success in that evaluation, as means over profiles with a Newcombe interval.

`--out` writes `coverage.csv`, `constraints.csv`, `actions.csv` and `summary.json`.

`vehicle_weighted` observations are refused, as they are not binary. Observations are rebuilt exactly with `core.frames.FrameCodec` and `stack_rows`.

## Behaviour cloning

The `bc` learner fits PPO's actor-critic to the expert's actions in a demonstration dataset, by cross-entropy. Its checkpoints are PPO checkpoints to `load_policy` and `drl eval`.

- It learns from the **successful** episodes only (route completed with no infraction). All episodes stay recorded.
- It is for discrete action spaces and trains the encoder and actor. The critic keeps its initial weights.
- `total_timesteps` counts gradient steps, not environment steps, and has no default. Batches are drawn uniformly over decisions, with replacement; classes are not reweighted.
- A seed sets the initial weights and the batches. On a CPU with the same number of threads, the same seed and dataset give identical weights, and a resumed learner matches an uninterrupted one. Resuming on another dataset is refused.
- Judge its accuracy against `diagnostics/majority_accuracy`, what always playing the most common action scores.

```bash
uv run --locked drl data record bc_baseline pilot --out datasets/pilot
uv run --locked drl train bc_baseline pilot --seed 10000 --dataset datasets/pilot
uv run --locked drl train bc_baseline pilot --seed 10000 --resume   # only if it was interrupted
uv run --locked drl eval runs/bc_baseline/pilot/seed_10000 --episodes 52 --name check
```

- `bc_baseline` holds proof-of-concept placeholders: neither the dataset nor `total_timesteps` is fixed. Use `pilot` (tuning seeds, tuning split) for proofs of concept and to choose them. `bc` (training seeds) is evaluated on the eval split: it trains the same number of steps, its final checkpoint is the one reported, and nothing is chosen on it.
- `drl train` builds no training envs for `bc`, so `--num-envs` has no effect. Evaluation is the same as for the other learners. PPO, DQN, SAC and SAC-Discrete refuse `--dataset`.
- A dataset is refused, before the run is created, if its observations, actions, simulator settings or wrappers differ from the experiment's (reward, episode length, display and metric settings may differ), if it is unfinished, or if it holds a scene of a tuning or eval split the experiment is evaluated on.
- `--dataset-episodes N` learns from N successful episodes spread over the profiles. Smaller sets are nested in larger ones, for choosing the dataset's size.
- `config.yaml` records the dataset's path, hashes, counts and simulator. `--resume` needs the same demonstrations: give `--dataset` again only if the folder moved.
- `--eval-every` and `--checkpoint-every` count gradient steps here, 10,000 each by default.
- `drl tune` does not support `bc`.
- On Slurm, add `DATASET=DIR` to `infra/slurm/train_array.sh`.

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
| `collisions_per_km` and by type | Per suite, family, profile and variant of a run: collisions over distance driven (both summed over its episodes); then the mean over those, so profiles weigh the same whatever their route lengths. The same in `drl report aggregate`, `drl report tables` and the training and tuning summary. Undefined if one of them drove no distance. |

Driving Score: `DS = RC × Π coefficient^count`, where route completion `RC = max(0, (route_progress_m − distance_offroad_m) / route_length_m)`, so only a run that completes its route without leaving the road has `RC = 1`. Coefficient tables are versioned and every summary records the one used:

| Table | Pedestrian | Vehicle | Layout | Red light | Route deviation | Sustained off-road |
| --- | --- | --- | --- | --- | --- | --- |
| `penalties_v1` | 0.50 | 0.60 | 0.65 | 0.70 | — | — |
| `penalties_v2` (default) | 0.50 | 0.60 | 0.65 | 0.70 | 0.70 | 0.70 |

An infraction type a table does not list is an error. Statistics follow rliable (IQM, stratified bootstrap percentile intervals, probability of improvement) and are computed with a vectorised bootstrap seeded per call, so results do not depend on other code using NumPy's global random state; tests compare them with `rliable==1.2.0`.

## Scene libraries

The `navigation_v2` suite enables Town01 traffic lights in all four profiles across the train, tuning and eval splits. The `no_traffic` profile removes background vehicles and keeps the lights. Build a fresh library before running library-backed studies. Older `navigation_v1` caches lack signals and use different seeds.

```bash
uv run --locked drl scene build --suite navigation_v2 --shards 4 --out libs/navigation_v2.db
uv run --locked drl scene verify --library libs/navigation_v2.db --content-check --replay-sample 5
```

Verification checks for stored traffic lights and reports route overlap across splits. Resolve shared routes before running `drl scene freeze --library libs/navigation_v2.db` for a benchmark. A scene may have working signals outside the ego route.

For multi-node/Slurm builds, pass `--shards N --shard-index I` per job and combine shards with `drl scene merge --out libs/navigation_v2.db --inputs 'libs/shard_*.db'`. Library-backed studies use `name: library` protocols with `env.scene_library.enabled: true`, `read_only: true`, and `require_hit: true`.

Of the commands listed by `drl --help`, `report curves` and `bench throughput` are not implemented yet.

## Layout and outputs

`src/carlabev_lab/` is layered, and `tests/lab/test_architecture.py` enforces the imports between layers.

| Package | Contents |
| --- | --- |
| `core` | Interfaces and records |
| `config` | Study loading and validation |
| `envs` | Environment factory, reset protocols; the only package that imports CarlaBEV |
| `models`, `algorithms`, `policies` | Networks; learners `ppo`, `dqn`, `sac`, `sac_discrete` and `bc`; inference |
| `data`, `tuning` | Scene libraries and demonstration datasets; hyperparameter search |
| `training`, `evaluation`, `metrics` | Runner and callbacks, fixed-list evaluation, aggregation |
| `tracking`, `cli` | Run folders, seeds, logs; commands |

`provenance.json` identifies the simulator by version, by commit (when installed from git) and by a hash of its source, which also identifies an editable install.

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

Channel counts emitted by the simulator at `frame_stack=4` and the default `obs_size=[128, 128]`, the native raster at 0.5 m per pixel (smaller sizes resample the semantic classes). The encoder sizes its linear layer from `observation_space.shape` and fixes input scaling from `observation_space.high` at construction:

| `obs_mode` | `semantic_mask_ch` | `temporal_fusion_mode` | Shape (`C, H, W`) | Dtype / range |
| --- | --- | --- | --- | --- |
| `bev_rgb` | — | `stack` | `(4, 128, 128)` | `uint8` `[0, 255]` |
| `bev_semantic` | `binary` | `stack` | `(4, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `2-class` | `stack` | `(8, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `4-class` | `stack` | `(16, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `5-class` | `stack` | `(20, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `stack` | `(24, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `7-class` | `stack` | `(28, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `vehicle_temporal` | `(8, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `6-class` | `vehicle_weighted` | `(6, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `7-class` | `vehicle_temporal` | `(9, 128, 128)` | `float32` `[0, 1]` |
| `bev_semantic` | `7-class` | `vehicle_weighted` | `(7, 128, 128)` | `float32` `[0, 1]` |

## Action spaces and seeds

A study picks a simulator action profile with `env.action_profile_id` and can reshape it with an action wrapper from `carlabev_lab.envs.actions`:

| Action space | Study settings | Policy head |
| --- | --- | --- |
| 30 discrete actions | `action_profile_id: discrete30_v1` | categorical |
| 16 or 10 of them | `discrete30_v1` plus `DiscreteSubset` with `subset: discrete30_sub16_v1` or `discrete30_sub10_v1` | categorical |
| Gas, steering, brake | `action_profile_id: continuous_gsb_v1` | squashed Gaussian (`continuous_head: squashed_gaussian`, the default) |
| Steering and combined acceleration in [-1, 1] | `continuous_gsb_v1` plus `Continuous2D` | Beta (`continuous_head: beta` in the PPO parameters) |

The subsets keep braking, straight driving at every throttle level and the sharpest low-speed turns of `discrete30_v1`, so only the number of actions changes; they are defined by their (gas, steer, brake) entries and checked against the simulator's table. `Continuous2D` plays positive acceleration as throttle and negative as brake. The Beta head draws each dimension from Beta(α, β) with α, β = softplus + 1 and acts with the mode when evaluating deterministically. `drl config validate` rejects a head that does not fit the study's final action space.

Seeds come from disjoint ranges (`tracking/seeding.py`), so decision-making runs never share a seed with runs that support claims:

| Namespace | Seeds | Used by |
| --- | --- | --- |
| `train` | 0–9999 | Studies with `seed_namespace: train` (the default) |
| `tuning` | 10000–19999 | Studies with `seed_namespace: tuning`, e.g. ablations |
| `evaluation` | 20000–29999 | The fixed evaluation episode list (20000) |

`drl train` refuses a seed outside its study's namespace before creating anything.

The `action_trainer_ablation` study crosses the four non-Gaussian action spaces above with reward clipping or normalisation, return normalisation off or on, and three entropy schedules (`ent_coef` 0.015 with cosine decay to 0.2× or 0.5×, or constant): 48 experiments of 999,936 steps (279 rollouts of 14 × 256, about 1M). `tools/action_trainer_ablation.py` writes the YAML; edit the tool, not the file. It needs the `navigation_v2` library (see [Scene libraries](#scene-libraries)). With tuning seeds 10000–10004:

```bash
mkdir -p logs
STUDY=action_trainer_ablation \
EXPERIMENTS="$(uv run --locked python tools/action_trainer_ablation.py --names)" \
SEEDS="10000 10001 10002 10003 10004" sbatch --array=0-239 infra/slurm/train_array.sh
```

## Off-policy learners

Three learners share one off-policy loop (`algorithms/off_policy.py`) and a compact replay memory (`algorithms/replay.py`):

| Algorithm | Action space | Policy | Evaluation (`policy_mode: deterministic`) |
| --- | --- | --- | --- |
| `dqn` | discrete | ε-greedy on Q-values; Double-DQN target by default (`double_q`) | argmax Q |
| `sac` | bounded continuous (e.g. `Continuous2D`) | tanh-squashed Gaussian, twin critics, tuned entropy weight α | squashed mean |
| `sac_discrete` | discrete | categorical, twin critics, tuned α; expectations over actions are exact | most probable action |

`drl config validate` refuses a learner paired with an action space it does not support (after wrappers). The `off_policy_baselines` study runs all three on the navigation library.

**The shared loop.**

- Every vector step counts `num_envs` environment steps, as for PPO.
- Actions are uniformly random for the first `learning_starts` environment steps. After that, the loop runs `gradient_steps` updates per `train_every_env_steps` environment steps. The ratio is tracked with integers, so it is exact and survives a resume.
- Targets drop the bootstrap only where an episode terminated. Time limits and the restarts made at checkpoints keep it.
- With `reward: clip` (the default, as for PPO), rewards are clipped to [−1, 1] when sampled; the replay keeps raw rewards.

**Replay.**

- Only the newest frame of each step is stored: bit-packed for semantic masks, raw bytes for images. Frame stacks are rebuilt on sampling and never cross an episode start. `drl train` passes the study's frame stack. Fused temporal modes are stored whole.
- For the first `verify_steps` vector steps, each insert checks that storage is lossless (binary values, one-frame shifts, reset padding) and raises otherwise.
- A 4 × 7-class 128 × 128 observation stores 14,336 bytes per step, so `buffer_frames: 500000` is about 6.7 GiB.
- On a GPU, sampled frames are moved encoded (about 8× less data) and decoded there.

**Checkpoints.**

- `last.pt` holds the replay, so a run resumes exactly. `final.pt` is the same state without the replay: a finished run is never resumed, so resuming from `final.pt` is refused.
- Replay arrays are saved as tensors (about 7 s for 6.7 GiB), and `--resume` loads the checkpoint to the CPU.
- A checkpoint with a full replay is several GiB, so these learners checkpoint every 250,000 environment steps by default (PPO: 100,000).

**Defaults** (placeholders until tuned; change them in the study, under `algorithm.params`):

| Setting | `dqn` | `sac` / `sac_discrete` |
| --- | --- | --- |
| `total_timesteps` | 4,999,680 | 4,999,680 |
| `buffer_frames`, `batch_size`, `gamma` | 500,000, 256, 0.995 | 500,000, 256, 0.995 |
| `learning_starts` | 50,000 | 20,000 |
| `train_every_env_steps`, `gradient_steps` | 4, 1 | 4, 1 |
| Learning rates | `learning_rate` 1e-4 | `actor_lr`, `critic_lr`, `alpha_lr` 3e-4 |
| Target network | hard copy every `target_update_every` 8,000 steps (or `target_update: polyak`, `tau`) | Polyak, `tau` 0.005 |
| Exploration | ε from 1.0 to 0.05 over `eps_fraction` 0.1 of the budget | α tuned (`autotune`), `init_alpha` 0.1 |
| Target entropy | — | `sac`: −dim(A); `sac_discrete`: `target_entropy_ratio` 0.98 × log \|A\| |
| Other | `huber_delta` 1.0, `max_grad_norm` 10 | critic `hidden` 256 |

**The 30 discrete actions** (`discrete30_v1`, used by `dqn`, `sac_discrete` and PPO). Each action is (gas, steer, brake):

| Index | Gas | Steer | Brake |
| --- | --- | --- | --- |
| 0 | 0.0 | 0.0 | 1.0 |
| 1–9 | 0.7 | −0.5, −0.3, −0.2, −0.1, 0, 0.1, 0.2, 0.3, 0.5 | 0.0 |
| 10–20 | 0.3 | −0.7, −0.5, −0.3, −0.2, −0.1, 0, 0.1, 0.2, 0.3, 0.5, 0.7 | 0.0 |
| 21–29 | 0.0 | −1.0, −0.6, −0.3, −0.1, 0, 0.1, 0.3, 0.6, 1.0 | 0.0 |

## Hyperparameter tuning

Search on tuning data, freeze the result, and load it in claim runs:

```bash
uv run --locked drl tune run baseline_tuning dqn --num-envs 14            # one worker
uv run --locked drl tune freeze baseline_tuning dqn                       # configs/hparams/baseline_tuning_dqn_v1.yaml
uv run --locked drl train off_policy_baselines dqn --seed 0 --hparams configs/hparams/baseline_tuning_dqn_v1.yaml
```

**Tuning and evaluation data stay apart.**

- A study's `seed_namespace` decides what it may touch. Training always draws from the library's `train` split.
- Studies on training seeds (claim runs) never use the `tuning` split, and studies on tuning seeds never use the `eval` split. A specification that mixes them does not load.
- Only studies on tuning seeds may have a `tuning:` block. `drl train` never prunes, even on such a study.

**The `tuning:` block.**

- **What is optimised:** `objective`, a metric the periodic evaluation reports; its direction is known, so it is not declared.
- **Trials and budget:** `trials`, `seeds_per_trial` and `budget` (the environment steps of each trial seed).
- **Evaluation:** `eval_every` and `eval_episodes`.
- **Search:** `pruner` (`median` with a `warmup_fraction` of the budget, and `startup_trials`; or `none`), `sampler` (`tpe` or `random`, seeded), and `space`: per learner parameter, `float` or `int` (optionally `log`) with `low`/`high`, or `categorical` with `choices`.
- A study's `base` can hold the shared settings and each experiment its own `space`.

`drl config validate` refuses:

- objectives without a known direction;
- parameters the learner does not have, or values it rejects;
- budgets a trial could not reach exactly for some discrete choice (checked for 14 environments; `drl tune run` checks again for the number it runs with).

**How trials run.**

- Every trial trains the same tuning seeds (10000, 10001, …), so configurations are compared on identical seeds.
- The first seed reports its objective after each periodic evaluation, keyed by the scheduled step (a multiple of `eval_every`, so trials with different update cycles are compared), and may be pruned once the warm-up is over. Trials that survive train the other seeds, and a trial's value is their mean.
- Trials train exactly as `drl train` does, each seed in `runs/tuning/<study>/<experiment>/trial_NNNN/seed_S`, whose `config.yaml` records the sampled values. A trial checkpoints only at its end: trials are not resumed.
- The study is an Optuna journal file, `results/<simulator version>/tuning/<study>/<experiment>.journal`, which works on shared filesystems. It records the search it was created for, and reopening it with a different search is refused; only `trials` may grow.

**Several workers** can share one study, e.g. a Slurm array running the same `drl tune run` command.

- Each worker offsets the sampler seed by `--worker` (default: the array index), so workers do not repeat trials.
- Workers stop once the study has `trials` finished (complete or pruned) trials. `--trials` caps one worker.

**Stopped and dead workers.** The journal storage has no heartbeat of its own.

- Each running trial keeps a heartbeat file (`<experiment>.alive/`) fresh every `--heartbeat-interval` seconds (60).
- Before each trial, a worker fails the running trials whose heartbeat is older than `--stale-after` seconds (600) and queues their parameters again, once. A retry that dies is not retried again.
- SIGTERM (e.g. a Slurm time limit) fails and re-queues the worker's own trial, and the worker exits with 143.
- Failed trials do not count towards `trials`. The partial run folder of a dead trial is left on disk.

**Freezing and loading.**

- `drl tune freeze` writes the best trial's parameters with its value, seeds, per-seed values, the study file's hash and the simulator version, to the next free `configs/hparams/<study>_<experiment>_vN.yaml`. It never overwrites.
- `drl train --hparams` merges those parameters into the experiment's (the experiment keeps its own budget), refuses a file for another algorithm, and records the file and its hash in the run's `config.yaml`. Resuming with a different file is refused.

The `baseline_tuning` study tunes PPO, DQN, SAC-Discrete and SAC with the same tuning budget; a test enforces the equal budget. Its search spaces are preliminary (see the study file). It does not search the update-to-data ratio, batch size or replay size, which set each trial's compute.

## Development

```bash
uv run --locked pytest
uv run --locked ruff check .
```

## License

CarlaBEV Lab is licensed under the [Apache License 2.0](LICENSE).
