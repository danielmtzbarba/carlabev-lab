import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml

from carlabev_lab.config.spec import RunSpec
from carlabev_lab.tracking.provenance import write_provenance


@dataclass(frozen=True)
class RunDirectory:
    root: Path

    @classmethod
    def for_run(cls, base: Path, spec: RunSpec, seed: int) -> "RunDirectory":
        return cls(base / spec.study_id / spec.experiment / f"seed_{seed}")

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def provenance(self) -> Path:
        return self.root / "provenance.json"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def episodes(self) -> Path:
        return self.root / "episodes"

    @property
    def finished(self) -> bool:
        """`final.pt` is the last file a run writes, after its final evaluation."""
        return (self.checkpoints / "final.pt").is_file()

    def create(self, spec: RunSpec, seed: int, *, repo: Path, **settings) -> None:
        """Refuses to reuse a directory, so a run is never overwritten. The
        directory appears complete or not at all, so a run that exists resumes."""
        if self.root.exists():
            raise FileExistsError(f"{self.root} already exists")
        # Hidden, so no report or glob takes it for a run.
        unique = f".{self.root.name}.{uuid.uuid4().hex}.creating"
        staged = type(self)(self.root.with_name(unique))
        staged.root.mkdir(parents=True)
        try:
            staged._write(spec, seed, repo=repo, settings=settings)
            os.rename(staged.root, self.root)  # fails on a run created meanwhile
        finally:
            shutil.rmtree(staged.root, ignore_errors=True)

    def _write(self, spec: RunSpec, seed: int, *, repo: Path, settings: dict) -> None:
        self.checkpoints.mkdir()
        self.episodes.mkdir()
        payload = {"seed": seed, **settings, "spec": spec.model_dump(mode="json")}
        self.config.write_text(yaml.safe_dump(payload, sort_keys=False))
        files: dict[str, Path] = {}
        if spec.env.scene_library.enabled and spec.env.scene_library.path:
            files["scene_library"] = Path(spec.env.scene_library.path)
        for ref in (spec.train, *spec.eval.protocols):
            if ref.name == "library" and "manifest" in ref.params:
                split = ref.params.get("split", "unknown")
                files[f"manifest:{split}"] = Path(ref.params["manifest"])
        write_provenance(self.provenance, repo, files=files)
