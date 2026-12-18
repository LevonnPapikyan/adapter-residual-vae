"""Every checkpoint of a pair on the test documents: the training curves and the PCA maps of mu.

    python -m experiments.factorization.trajectory --config configs/paper/trajectory.json
    python -m experiments.factorization.trajectory --config configs/paper/trajectory.json --from-cache

1. encode each checkpoint into ``features/`` (needs the GPU),
2. score each one and write ``results.json``,
3. project mu at ``map_steps`` on its first two principal components.

``--from-cache`` skips step 1 and loads no model, so it needs no GPU. A checkpoint already
in the cache is not encoded again, so a job that was stopped can simply be submitted again.
"""

from __future__ import annotations

from dataclasses import asdict
import os

from experiments.factorization.config import TrajectoryConfig, parse_trajectory_config
from experiments.factorization.trajectory_cache import TrajectoryPaths
from experiments.factorization.trajectory_results import build_maps, build_results


def run_trajectory(*, config: TrajectoryConfig) -> None:
    """The three steps above, or the last two with ``from_cache``."""

    paths = TrajectoryPaths(output_dir=config.output_dir)
    if not config.from_cache:
        from experiments.factorization.trajectory_encode import encode_everything  # loads transformers, needs no GPU to import

        encode_everything(config=config, paths=paths)
    build_results(config=config, paths=paths)
    build_maps(config=config, paths=paths)


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    config = parse_trajectory_config(argv)
    print(asdict(config), flush=True)
    run_trajectory(config=config)


if __name__ == "__main__":
    main()
