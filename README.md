# CarlaBEV Lab

A Python lab for training and evaluating PPO driving policies in [CarlaBEV](https://github.com/danielmtzbarba/carlabev-env). Experiments are grouped into studies that define observations, actions, and the scenarios used for training and evaluation.

<img src="docs/medium_scene_representative_rgb.png" alt="Bird’s-eye view of a representative Town01 scene" width="320">

*Town01 scene used for the lab’s observation comparisons.*

## Install and run

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the repository root, install the locked dependencies and check the CLI.

```bash
uv sync --locked
uv run --locked drl --help
```

The lockfile installs [CarlaBEV 0.9.0](https://pypi.org/project/carlabev/0.9.0/) from PyPI, including the map assets used by diagnostics. To generate and render one seeded scene with the default difficulty presets, run:

```bash
uv run --locked drl diagnostics seed-scenes full --seeds 42 --samples-per-seed 1
```

Diagnostics save their summaries and figures under `results/seed_scene_diagnostics/`.

## Studies

| Study | Purpose |
| --- | --- |
| `PPO_NAVIGATION` | Train and evaluate route following in procedurally generated Town01 scenes. |
| `EDGE_CASE_SCENARIOS` | Evaluate policies on authored pedestrian crossings, lead vehicle braking, and red light violations. |
| `PPO_NAVIGATION_DIFFICULTY` | Compare navigation experiments across traffic difficulty settings. |
| `PPO_NAVIGATION_MEDIUM_*` | Compare observations at medium difficulty, including field of view anchors, semantic channels, and temporal fusion. |

A study defines experiments and their reset protocols. Select a study and experiment with `--study-id` and `--exp-id`. Study definitions and IDs are in the [study registry](src/config/studies/registry.py).

## Train and evaluate

```bash
uv run --locked drl train exp --study-id PPO_NAVIGATION --exp-id 26
uv run --locked drl eval exp --study-id PPO_NAVIGATION --exp-id 26
```

On this baseline, the lab forwards a curriculum setting, `max_vehicles`, to CarlaBEV 0.9.0, which rejects it during config validation. The training and evaluation commands require that compatibility fix.

Evaluation uses the latest run for the selected study and experiment. Optuna tuning runs through `drl tune run`, and `drl results leaderboard` summarizes completed trials from the study’s SQLite database.

## Report on archived studies

Pass an archived SQLite snapshot to a reporting command with `--archive-db`.

```bash
uv run --locked drl results top-trials \
  --archive-db result-studies/carlabev-0.1.0/ppo_navigation_difficulty_temporal_fusion_optuna.db
```

The same option works with `top-experiments`, `leaderboard`, `confirmation-summary`, and `drl tune analyze`. If an archive contains multiple Optuna studies, pass the stored study name with `--study-id`. Reports read the snapshot directly in read-only mode.

## Layout and outputs

- `src/config/studies/` contains study definitions and experiment settings.
- `src/agents/`, `src/trainers/`, and `src/eval/` contain the PPO policy, training loop, and evaluator.
- `assets/scenes/` contains authored scenarios. The [observation gallery](docs/README.md) shows example RGB frames and semantic channels.
- `runs/<study_id>/exp_<exp_id>/trial_<id>/seed_<seed>/` contains run configuration, checkpoints, and evaluation artifacts. Manual runs use `trial_manual`.
- `results/` holds study databases. `result-studies/carlabev-0.1.0/` holds archived databases from the earlier simulator version.

## Development

```bash
uv sync --locked
uv run --locked pytest
```

The tests cover study configuration, CLI dispatch, reset protocols, PPO training and evaluation, and tuning. On this baseline, four tests fail at the config validation issue described above.

## License

CarlaBEV Lab is licensed under the [Apache License 2.0](LICENSE).
