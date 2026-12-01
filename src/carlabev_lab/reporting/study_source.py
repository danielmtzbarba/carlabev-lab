from pathlib import Path

import optuna

from src.config.experiment_loader import get_study_db_path, get_study_name


def archive_sqlite_uri(path: Path) -> str:
    """Open a static SQLite snapshot without creating or changing database files."""
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected an archived SQLite file: {path}")
    return f"{path.as_uri()}?mode=ro&immutable=1"


def load_archived_study(uri: str, study_name: str | None) -> optuna.Study:
    storage = f"sqlite:///{uri}&uri=true"
    if study_name is None:
        names = optuna.get_all_study_names(storage)
        if len(names) != 1:
            available = ", ".join(sorted(names)) or "(none)"
            raise ValueError(f"Specify --study-id with a stored study name. Available: {available}")
        study_name = names[0]
    return optuna.load_study(study_name=study_name, storage=storage)


def load_report_study(
    study_id: str | None, archive_db: Path | None, *, default_study_id: str = "PPO_NAVIGATION"
) -> tuple[optuna.Study, str]:
    if archive_db is not None:
        study = load_archived_study(archive_sqlite_uri(archive_db), study_id)
        return study, study.study_name

    study_id = study_id or default_study_id
    study = optuna.load_study(
        study_name=get_study_name(study_id),
        storage=f"sqlite:///{get_study_db_path(study_id)}",
    )
    return study, study_id
