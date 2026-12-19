# AGENTS.md

Training lab for CarlaBEV. Read `README.md` for the commands and layout.

- Code lives in `src/carlabev_lab/`. `tests/lab/test_architecture.py` lists which package may import which; only `envs` imports CarlaBEV.
- Experiments are declared in `configs/studies/*.yaml`. Add or change YAML, not code, to add an experiment.
- Algorithms and reset protocols are registered by name (`ALGORITHMS`, `PROTOCOLS`) with a pydantic `Params` model.
- New commands are a row in `cli/app.py`.
- CarlaBEV is pinned in `pyproject.toml`.
- Simulator and lab concerns are strictly separate. The lab reports what the simulator reports: it never recomputes, corrects or overrides simulator values, and never imports CarlaBEV internals to do so. If a value is wrong or missing, the change belongs in `carlabev-env`: open or reference an issue there and leave the lab unchanged until it is released.
- Verify with `uv run --locked pytest`, `uv run --locked ruff check .` and `uv run --locked drl config validate`.
- Memory: a local smoke run with 2 environments takes about 2 GB. Use few environments on a laptop.
