"""Command-line and JSON configuration of Experiment 2.

Training takes every option of ``experiments.factorization.train`` (the recipe is the same object, with
``num_topics`` the number of genres) and the options of ``CompositionSettings`` below. ``teacher`` and
``min_words`` are not used, and neither is ``val_frac``: the epoch is picked on ``val.json``. The small-run
option ``max_test_docs`` shortens both ``val.json`` and ``test.json`` during training.

Paths are relative to the repository root, the folder commands run from.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from core.factorization.checkpointing import recipe_from_values
from core.factorization.config import TrainingRecipe
from core.runs.io import parse_args_with_config, read_json, refuse_protected_path
from experiments.data.paths import PROTECTED_DIRS
from experiments.factorization.config import RUN_SETTINGS, TrainConfig, _train_config_from_values, build_train_parser

TRAIN_ON = ("all", "labelled")
ALIGN_MEANS = ("slice", "batch")


@dataclass(frozen=True)
class CompositionSettings:
    """What Experiment 2 adds to the single-latent recipe. Defaults are the paper's runs.

    Attributes
    ----------
    genre_target_on:
        The sentiment whose reviews carry the genre target (``"high"``, the 5-star column).
    sentiment_target_on:
        The genre whose reviews carry the sentiment target (``"Toys_and_Games"``, the Toys row).
    align_mean:
        ``"slice"`` averages each alignment term over the reviews it applies to; ``"batch"`` over the whole batch.
    label_smoothing:
        ``0`` gives one-hot targets; ``e > 0`` puts ``1 - e`` on the true class and spreads ``e`` over the others.
    sphere_tau:
        ``0`` leaves the latent means as they are; ``tau > 0`` projects them onto the sphere of radius ``tau``.
    train_on:
        ``"all"`` trains on every review (the reviews without a target through reconstruction only);
        ``"labelled"`` drops the reviews with no target from training and from the held-out loss.
    """

    genre_target_on: str = "high"
    sentiment_target_on: str = "Toys_and_Games"
    align_mean: str = "slice"
    label_smoothing: float = 0.0
    sphere_tau: float = 0.0
    train_on: str = "all"

    def __post_init__(self) -> None:
        if self.align_mean not in ALIGN_MEANS:
            raise ValueError(f"align_mean must be one of {ALIGN_MEANS}, got {self.align_mean!r}.")
        if self.train_on not in TRAIN_ON:
            raise ValueError(f"train_on must be one of {TRAIN_ON}, got {self.train_on!r}.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing!r}.")
        if self.sphere_tau < 0:
            raise ValueError(f"sphere_tau must be non-negative, got {self.sphere_tau!r}.")


SETTING_NAMES = tuple(field.name for field in fields(CompositionSettings))


def build_composition_train_parser() -> argparse.ArgumentParser:
    """Every option of the single-latent training, then the options of ``CompositionSettings``."""

    defaults = CompositionSettings()
    parser = build_train_parser()
    parser.description = "Train the genre and sentiment model of Experiment 2."
    parser.set_defaults(data_dir="data/amazon", output_dir="outputs/composition/seed_0/delta", num_topics=11, mu_from="delta")
    parser.add_argument("--genre-target-on", default=defaults.genre_target_on)
    parser.add_argument("--sentiment-target-on", default=defaults.sentiment_target_on)
    parser.add_argument("--align-mean", choices=ALIGN_MEANS, default=defaults.align_mean)
    parser.add_argument("--label-smoothing", type=float, default=defaults.label_smoothing)
    parser.add_argument("--sphere-tau", type=float, default=defaults.sphere_tau)
    parser.add_argument("--train-on", choices=TRAIN_ON, default=defaults.train_on)
    return parser


def composition_config_from_values(values: dict[str, Any]) -> tuple[TrainConfig, CompositionSettings]:
    """Split one flat set of values, as in a JSON config, into the training config and the settings."""

    values = {name: value for name, value in values.items() if name != "config"}
    settings = CompositionSettings(**{name: values.pop(name) for name in SETTING_NAMES})
    if isinstance(values.get("checkpoint_steps"), list):
        values["checkpoint_steps"] = tuple(values["checkpoint_steps"])
    return _train_config_from_values(values), settings


def parse_composition_train_config(argv: list[str] | None = None) -> tuple[TrainConfig, CompositionSettings, dict[str, Any]]:
    """Defaults, then ``--config FILE``, then the command line. Also returns the flat values, which the run saves."""

    values = vars(parse_args_with_config(build_composition_train_parser(), argv))
    values = {name: (str(value) if isinstance(value, Path) else value) for name, value in values.items() if name != "config"}
    config, settings = composition_config_from_values(dict(values))
    return config, settings, values


@dataclass(frozen=True)
class SavedRun:
    """What evaluation needs from a trained run's ``config.json``: the recipe, the settings and the data folder."""

    recipe: TrainingRecipe
    settings: CompositionSettings
    data_dir: Path


def load_run_config(run_dir: str | Path) -> SavedRun:
    """Read ``<run_dir>/config.json``. A setting it leaves out takes its default, which is the paper's value.

    No training config is built, so a run kept in a read-only folder such as ``models/`` can be evaluated.
    """

    values = read_json(Path(run_dir) / "config.json")
    settings = CompositionSettings(**{name: values[name] for name in SETTING_NAMES if name in values})
    skip = {*RUN_SETTINGS, *SETTING_NAMES, "config"}
    recipe = recipe_from_values({name: value for name, value in values.items() if name not in skip})
    return SavedRun(recipe=recipe, settings=settings, data_dir=Path(values.get("data_dir", "data/amazon")))


@dataclass(frozen=True)
class CompositionEvaluationConfig:
    """One evaluation of a trained run.

    Attributes
    ----------
    run_dir:
        The trained run: ``model.pt`` and ``config.json``.
    output_dir:
        Where ``scores.json``, ``samples.json`` and ``features.npz`` go.
    data_dir:
        ``None`` reads the data folder the run was trained on.
    device:
        ``None`` means the GPU when there is one.
    seed:
        Seeds torch before the generation.
    texts_per_cell:
        Reviews written for each (genre, sentiment) cell. The paper uses 50.
    generation_max_new_tokens, batch_size:
        Length of a written review, and reviews per encoder or decoder batch.
    max_test_per_cell:
        Small runs: keep only the first test reviews of each cell. Unset keeps them all.
    overwrite:
        Replace a ``scores.json`` already in ``output_dir``. Otherwise that is refused.
    """

    run_dir: Path
    output_dir: Path
    data_dir: Path | None = None
    device: str | None = None
    seed: int = 0
    texts_per_cell: int = 50
    generation_max_new_tokens: int = 96
    batch_size: int = 32
    max_test_per_cell: int | None = None
    overwrite: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_dir", Path(self.run_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.data_dir is not None:
            object.__setattr__(self, "data_dir", Path(self.data_dir))
        for name in ("texts_per_cell", "generation_max_new_tokens", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.max_test_per_cell is not None and (not isinstance(self.max_test_per_cell, int) or self.max_test_per_cell < 2):
            raise ValueError(f"max_test_per_cell must be at least 2 or unset, got {self.max_test_per_cell!r}.")
        refuse_protected_path(self.output_dir, protected_dirs=PROTECTED_DIRS)

    @property
    def is_partial(self) -> bool:
        """Whether a small-run option is set, so the numbers cannot match the paper's."""

        return self.max_test_per_cell is not None or self.texts_per_cell != 50


def build_composition_evaluation_parser() -> argparse.ArgumentParser:
    """Every evaluation setting as an option."""

    defaults = CompositionEvaluationConfig(run_dir=Path("."), output_dir=Path("outputs/composition/evaluation"))
    parser = argparse.ArgumentParser(description="Score a trained genre and sentiment model: the numbers of Experiment 2.")
    parser.add_argument("--run-dir", default="outputs/composition/seed_0/delta")
    parser.add_argument("--output-dir", default="outputs/composition/seed_0/delta/evaluation")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--texts-per-cell", type=int, default=defaults.texts_per_cell)
    parser.add_argument("--generation-max-new-tokens", type=int, default=defaults.generation_max_new_tokens)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-test-per-cell", type=int, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    return parser


def parse_composition_evaluation_config(argv: list[str] | None = None) -> CompositionEvaluationConfig:
    """Defaults, then ``--config FILE``, then the command line."""

    values = vars(parse_args_with_config(build_composition_evaluation_parser(), argv))
    values.pop("config", None)
    return CompositionEvaluationConfig(**values)


def settings_as_dict(settings: CompositionSettings) -> dict[str, Any]:
    """The settings as a plain dict, for ``scores.json``."""

    return asdict(settings)
