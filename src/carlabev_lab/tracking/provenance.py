import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import torch

from carlabev_lab.tracking.fingerprint import simulator_fingerprint

PACKAGES = (
    "carlabev",
    "carlabev-lab",
    "gymnasium",
    "numpy",
    "optuna",
    "pyarrow",
    "torch",
)


def _git(repo: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _source_commit(package: str) -> str | None:
    """Commit of a package installed from git; None for index or local installs."""
    try:
        text = distribution(package).read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


def collect_provenance(repo: Path, *, files: dict[str, Path] | None = None) -> dict:
    """What produced a run. `files` adds content hashes, e.g. of a scene library."""
    status = _git(repo, "status", "--porcelain")
    diff = _git(repo, "diff", "HEAD")
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "argv": sys.argv,
        "git": {
            "commit": _git(repo, "rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        },
        "files": {
            name: _sha256(path)
            for name, path in ({"uv.lock": repo / "uv.lock"} | (files or {})).items()
        },
        "packages": {name: _version(name) for name in PACKAGES},
        "carlabev_commit": _source_commit("carlabev"),
        # An editable install has no commit, and its code changes under one version.
        "carlabev_source_sha256": simulator_fingerprint(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "hostname": socket.gethostname(),
        "slurm": {
            key: value for key, value in os.environ.items() if key.startswith("SLURM_")
        },
    }


def write_provenance(path: Path, repo: Path, **kwargs) -> None:
    path.write_text(json.dumps(collect_provenance(repo, **kwargs), indent=2))
