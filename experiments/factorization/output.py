"""What a training or evaluation run prints and writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from core.runs.io import write_json

LABEL_H = "μ from h"
LABEL_DELTA = "μ from Δh"
LABEL_FROZEN = "frozen Qwen + linear map"
LABEL_LDA = "LDA on this text"


def print_row(label: str, values: Sequence[Any]) -> None:
    """One line of a printed table."""

    print(f"{label:32s}" + "".join(f"{value:>10}" for value in values))


def gpu_name(device: str) -> str | None:
    """The GPU's name. Rounding differs by GPU type, so it belongs with every number."""

    return torch.cuda.get_device_name(0) if device == "cuda" else None


def write_environment(*, output_dir: str | Path, device: str) -> None:
    """Write ``environment.json`` next to ``results.json``: the device and the versions behind the numbers."""

    import transformers  # slow to import, and only a run that used it gets here

    environment = {
        "device": device,
        "gpu": gpu_name(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    write_json(Path(output_dir) / "environment.json", environment, indent=1)
    print(f"environment: {environment}")


def refuse_existing_results(*, output_dir: str | Path, overwrite: bool) -> None:
    """Stop before anything is written when a run would replace the scores already in ``output_dir``."""

    path = Path(output_dir) / "results.json"
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists, and this run would replace it. Pick another output_dir, or pass --overwrite."
        )


def write_test_rows(*, run_dir: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write the per-epoch scores of a run."""

    write_json(Path(run_dir) / "test.json", rows, indent=1)


def write_results(*, output_dir: str | Path, results: Mapping[str, Any]) -> Path:
    """Write ``results.json``."""

    path = Path(output_dir) / "results.json"
    write_json(path, results, indent=1)
    print(f"wrote {path}")
    return path
