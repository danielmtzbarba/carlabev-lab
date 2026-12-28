"""Which simulator source produced a result."""

import hashlib
from importlib.util import find_spec
from pathlib import Path


def simulator_fingerprint() -> str:
    """SHA-256 of the installed simulator's code and JSON assets.

    An editable install reports no commit and keeps its version while its code
    changes, so this is what tells two simulators apart.
    """
    spec = find_spec("CarlaBEV")
    root = Path(spec.submodule_search_locations[0])
    files = sorted(
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob("*")
        if path.suffix in (".py", ".json") and path.is_file()
    )
    digest = hashlib.sha256()
    for name, path in files:
        content = path.read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()
