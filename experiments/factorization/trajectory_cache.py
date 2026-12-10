"""Where the trajectory analysis keeps things, so the scores and maps can be rebuilt without a GPU.

    output_dir/
      results.json                        every number
      features/labels.npz, labels.json    who each row is, and the teacher's answers
      features/{model}/run.json           steps, kept step, the md5 of each checkpoint
      features/{model}/float32_{step}.npz mu of the test texts at one checkpoint
      features/maps/{model}_mu.npz        t-SNE coordinates of mu at the map steps
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from core.runs.io import write_json

MODELS: tuple[str, ...] = ("h", "delta")


@dataclass(frozen=True)
class TrajectoryPaths:
    """The files under one ``output_dir``."""

    output_dir: Path

    @property
    def results(self) -> Path:
        return self.output_dir / "results.json"

    @property
    def features(self) -> Path:
        return self.output_dir / "features"

    @property
    def labels_npz(self) -> Path:
        return self.features / "labels.npz"

    @property
    def labels_json(self) -> Path:
        return self.features / "labels.json"

    def run_json(self, model: str) -> Path:
        return self.features / model / "run.json"

    def states(self, model: str, step: int) -> Path:
        return self.features / model / f"float32_{step}.npz"

    def maps(self, model: str) -> Path:
        return self.features / "maps" / f"{model}_mu.npz"


def file_md5(path: str | Path) -> str:
    """The md5 of a file; ties cached states to the checkpoint they came from."""

    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write_npz(path: str | Path, **arrays: Any) -> None:
    """Write an ``.npz`` under a temporary name first, so an existing file is always whole."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def write_json_whole(path: str | Path, payload: Any) -> None:
    """``write_json`` under a temporary name first, so an existing file is always whole."""

    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    write_json(temporary, payload, indent=1)
    os.replace(temporary, path)
