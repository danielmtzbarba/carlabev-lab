"""Sample a trial's parameters from a study's search space."""

from typing import Any

from carlabev_lab.config.spec import SearchRange

PRIMITIVE = (type(None), bool, int, float, str)


def suggest(trial, space: dict[str, SearchRange]) -> dict[str, Any]:
    """One value per parameter, drawn by the study's sampler.

    Categorical choices that Optuna cannot store (e.g. lists of channel widths)
    are drawn by index; the returned values are always the choices themselves.
    """
    params: dict[str, Any] = {}
    for name, search in space.items():
        if search.type == "float":
            params[name] = trial.suggest_float(
                name, search.low, search.high, log=search.log
            )
        elif search.type == "int":
            params[name] = trial.suggest_int(
                name, search.low, search.high, log=search.log
            )
        elif all(isinstance(choice, PRIMITIVE) for choice in search.choices):
            params[name] = trial.suggest_categorical(name, search.choices)
        else:
            index = trial.suggest_categorical(name, list(range(len(search.choices))))
            params[name] = search.choices[index]
    return params
