# AGENTS.md

Training lab for CarlaBEV. Read `README.md` for the commands and layout.

- Code lives in `src/carlabev_lab/`. `tests/lab/test_architecture.py` lists which package may import which; only `envs` imports CarlaBEV.
- Experiments are declared in `configs/studies/*.yaml`. Add or change YAML, not code, to add an experiment.
- Algorithms and reset protocols are registered by name (`ALGORITHMS`, `PROTOCOLS`) with a pydantic `Params` model.
- New commands are a row in `cli/app.py`.
- CarlaBEV is pinned in `pyproject.toml`. Route completion comes from `envs/progress.py`, not from the simulator's `final_progress`.
- Verify with `uv run --locked pytest`, `uv run --locked ruff check .` and `uv run --locked drl config validate`.
- Memory: a local smoke run with 2 environments takes about 2 GB. Use few environments on a laptop.
