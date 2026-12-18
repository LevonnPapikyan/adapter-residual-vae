"""Command-line and JSON configuration for training and evaluation.

Paths are relative to the repository root, the folder commands run from. The small-data
options (``max_*``) are for smoke tests; left unset they change nothing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from core.factorization.checkpointing import recipe_from_values
from core.factorization.config import TrainingRecipe
from core.runs.io import parse_args_with_config, refuse_protected_path
from experiments.data.paths import PROTECTED_DIRS


def _require_optional_positive_int(name: str, value: object) -> None:
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
        raise ValueError(f"{name} must be a positive integer or unset, got {value!r}.")


def _sorted_steps(name: str, values: Iterable[int]) -> tuple[int, ...]:
    values = tuple(values)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values):
        raise ValueError(f"{name} must be a list of non-negative integers, got {values!r}.")
    return tuple(sorted(set(values)))


@dataclass(frozen=True)
class TrainConfig:
    """One training run.

    Attributes
    ----------
    recipe:
        Every setting ``model.pt`` records.
    data_dir, output_dir:
        Read-only data folder and the run's own folder. A folder that already holds
        a ``model.pt`` is refused.
    device:
        ``None`` means the GPU when there is one.
    log_every:
        Steps between progress lines.
    max_train_texts:
        Smoke tests: keep only the first raw training posts.
    max_test_docs:
        Smoke tests: watch only the first test documents after each epoch.
    max_steps:
        Smoke tests: stop after this many steps. The schedule is unchanged.
    checkpoint_steps:
        Steps whose trained tensors go to ``checkpoints/``. Empty saves none; otherwise
        step 0 and the last step are saved too. Not part of the recipe.
    """

    recipe: TrainingRecipe
    data_dir: Path
    output_dir: Path
    device: str | None = None
    log_every: int = 100
    max_train_texts: int | None = None
    max_test_docs: int | None = None
    max_steps: int | None = None
    checkpoint_steps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "checkpoint_steps", _sorted_steps("checkpoint_steps", self.checkpoint_steps))
        if not isinstance(self.log_every, int) or self.log_every <= 0:
            raise ValueError(f"log_every must be a positive integer, got {self.log_every!r}.")
        _require_optional_positive_int("max_train_texts", self.max_train_texts)
        _require_optional_positive_int("max_test_docs", self.max_test_docs)
        _require_optional_positive_int("max_steps", self.max_steps)
        refuse_protected_path(self.output_dir, protected_dirs=PROTECTED_DIRS)


def build_train_parser() -> argparse.ArgumentParser:
    """Every training setting as an option. Defaults are the final runs' settings."""

    defaults = TrainingRecipe()
    parser = argparse.ArgumentParser(description="Train one topic-aligned VAE.")
    parser.add_argument("--base-model", default=defaults.model.base_model)
    parser.add_argument("--num-topics", type=int, default=defaults.model.num_topics)
    parser.add_argument("--teacher", default=defaults.teacher)
    parser.add_argument("--min-words", type=int, default=defaults.min_words)
    parser.add_argument("--train-encoder-lora", action=argparse.BooleanOptionalAction, default=defaults.model.train_encoder_lora)
    parser.add_argument("--mu-from", choices=["h", "delta"], default=defaults.model.mu_from)
    parser.add_argument("--lora-rank", type=int, default=defaults.model.lora.rank)
    parser.add_argument("--lam", type=float, default=defaults.model.objective.lam)
    parser.add_argument("--beta", type=float, default=defaults.model.objective.beta)
    parser.add_argument("--num-epochs", type=int, default=defaults.num_epochs)
    parser.add_argument("--val-frac", type=float, default=defaults.val_frac)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--encoder-max-tokens", type=int, default=defaults.model.encoder_max_tokens)
    parser.add_argument("--decoder-max-tokens", type=int, default=defaults.model.decoder_max_tokens)
    parser.add_argument("--lr-encoder-lora", type=float, default=defaults.lr_encoder_lora)
    parser.add_argument("--lr-decoder-lora", type=float, default=defaults.lr_decoder_lora)
    parser.add_argument("--lr-linear-maps", type=float, default=defaults.lr_linear_maps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--use-generator", action=argparse.BooleanOptionalAction, default=defaults.model.use_generator)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/factorization")
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--max-train-texts", type=int, default=None)
    parser.add_argument("--max-test-docs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=[])
    return parser


RUN_SETTINGS = ("data_dir", "output_dir", "device", "log_every", "max_train_texts", "max_test_docs", "max_steps", "checkpoint_steps")


def _train_config_from_values(values: dict[str, Any]) -> TrainConfig:
    run_settings = {name: values[name] for name in RUN_SETTINGS}
    recipe_values = {name: value for name, value in values.items() if name not in RUN_SETTINGS and name != "config"}
    return TrainConfig(recipe=recipe_from_values(recipe_values), **run_settings)


def parse_train_config(argv: list[str] | None = None) -> TrainConfig:
    """Defaults, then ``--config FILE``, then the command line."""

    return _train_config_from_values(vars(parse_args_with_config(build_train_parser(), argv)))


def train_config_from_file(path: str | Path, **overrides: Any) -> TrainConfig:
    """A JSON config with some settings changed, named as in the JSON file."""

    values = vars(parse_args_with_config(build_train_parser(), ["--config", str(path)]))
    unknown = sorted(set(overrides) - set(values))
    if unknown:
        raise ValueError(f"Unknown settings: {unknown}.")
    return _train_config_from_values({**values, **overrides})


@dataclass(frozen=True)
class EvaluationConfig:
    """One evaluation of a trained pair.

    Attributes
    ----------
    runs_dir:
        Folder holding the two runs, ``h/`` and ``delta/``.
    base_model:
        The language model they were trained on; plain, it is also the frozen baseline.
    data_dir:
        Read-only data folder.
    output_dir:
        Where ``results.json`` and ``environment.json`` go.
    device:
        ``None`` means the GPU when there is one.
    seed:
        Seeds torch before the frozen baseline's linear map.
    max_docs, max_train_texts:
        Smoke tests: keep only the first documents of each list.
    encoder_max_tokens:
        Smoke tests: read fewer tokens than the runs were trained with.
    linear_map_steps:
        Fixed by the paper's runs; smaller values are for smoke tests.
    overwrite:
        Replace a ``results.json`` already in ``output_dir``. Otherwise that is refused.
    """

    runs_dir: Path
    base_model: str
    data_dir: Path
    output_dir: Path
    device: str | None = None
    seed: int = 0
    max_docs: int | None = None
    max_train_texts: int | None = None
    encoder_max_tokens: int | None = None
    linear_map_steps: int = 500
    overwrite: bool = False

    def __post_init__(self) -> None:
        for name in ("runs_dir", "data_dir", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        _require_optional_positive_int("max_train_texts", self.max_train_texts)
        _require_optional_positive_int("encoder_max_tokens", self.encoder_max_tokens)
        _require_optional_positive_int("linear_map_steps", self.linear_map_steps)
        if self.max_docs is not None and (not isinstance(self.max_docs, int) or self.max_docs < 5):
            raise ValueError(f"max_docs must be at least 5, the language probe's folds, or unset; got {self.max_docs!r}.")
        refuse_protected_path(self.output_dir, protected_dirs=PROTECTED_DIRS)

    @property
    def is_partial(self) -> bool:
        """Whether a small-data option is set, so the numbers cannot match the paper's."""

        return (
            self.max_docs is not None
            or self.max_train_texts is not None
            or self.encoder_max_tokens is not None
            or self.linear_map_steps != 500
        )


def build_evaluation_parser() -> argparse.ArgumentParser:
    """Every evaluation setting as an option."""

    parser = argparse.ArgumentParser(description="Score a trained pair.")
    parser.add_argument("--runs-dir", default="models/final_0.5b")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-train-texts", type=int, default=None)
    parser.add_argument("--encoder-max-tokens", type=int, default=None)
    parser.add_argument("--linear-map-steps", type=int, default=500)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    return parser


def parse_evaluation_config(argv: list[str] | None = None) -> EvaluationConfig:
    """Defaults, then ``--config FILE``, then the command line."""

    values = vars(parse_args_with_config(build_evaluation_parser(), argv))
    values.pop("config")
    return EvaluationConfig(**values)


@dataclass(frozen=True)
class TrajectoryConfig:
    """One analysis of a checkpointed pair.

    Attributes
    ----------
    runs_dir:
        Folder holding the two runs, ``h/`` and ``delta/``, each with ``checkpoints/``. Read only.
    data_dir:
        Read-only data folder.
    output_dir:
        ``results.json`` and ``features/`` (the cache) go here.
    device:
        ``None`` means the GPU when there is one.
    batch_size:
        Texts per batch, as in the evaluation.
    map_steps:
        The steps wanted on the PCA maps. The nearest saved step stands in for each.
    max_docs, max_train_texts:
        Smoke tests: keep only the first documents of each list. ``max_train_texts`` must
        be the value the runs were trained with, so the held-out split comes out the same.
    from_cache:
        Encode nothing and load no model: scores and maps from the cache, no GPU.
    """

    runs_dir: Path
    data_dir: Path
    output_dir: Path
    device: str | None = None
    batch_size: int = 32
    map_steps: tuple[int, ...] = (0, 10, 20, 50, 100, 200, 400, 825, 1650, 2200)
    max_docs: int | None = None
    max_train_texts: int | None = None
    from_cache: bool = False

    def __post_init__(self) -> None:
        for name in ("runs_dir", "data_dir", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        object.__setattr__(self, "map_steps", _sorted_steps("map_steps", self.map_steps))
        _require_optional_positive_int("batch_size", self.batch_size)
        _require_optional_positive_int("max_train_texts", self.max_train_texts)
        if not self.map_steps:
            raise ValueError("map_steps must name at least one step.")
        if self.max_docs is not None and (not isinstance(self.max_docs, int) or self.max_docs < 5):
            raise ValueError(f"max_docs must be at least 5, the language probe's folds, or unset; got {self.max_docs!r}.")
        refuse_protected_path(self.output_dir, protected_dirs=PROTECTED_DIRS)

    @property
    def is_partial(self) -> bool:
        """Whether a small-data option is set, so the numbers cannot match the paper's."""

        return self.max_docs is not None or self.max_train_texts is not None


def build_trajectory_parser() -> argparse.ArgumentParser:
    """Every trajectory setting as an option."""

    parser = argparse.ArgumentParser(description="Every checkpoint of a pair on the test documents.")
    parser.add_argument("--runs-dir", default="outputs/checkpointed")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/checkpointed")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--map-steps", type=int, nargs="*", default=[0, 10, 20, 50, 100, 200, 400, 825, 1650, 2200])
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-train-texts", type=int, default=None)
    parser.add_argument("--from-cache", action=argparse.BooleanOptionalAction, default=False)
    return parser


def parse_trajectory_config(argv: list[str] | None = None) -> TrajectoryConfig:
    """Defaults, then ``--config FILE``, then the command line."""

    values = vars(parse_args_with_config(build_trajectory_parser(), argv))
    values.pop("config")
    return TrajectoryConfig(**values)


@dataclass(frozen=True)
class GenerationConfig:
    """One generation run of a trained pair.

    Attributes
    ----------
    runs_dir:
        Folder holding the two runs, ``h/`` and ``delta/``. Read only.
    data_dir:
        Read-only data folder.
    output_dir:
        Where ``results.json``, ``samples.json``, ``written.json`` and ``environment.json`` go.
    device:
        ``None`` means the GPU when there is one.
    seed:
        Seeds torch before each model writes: the sampled latents, then the decoder's sampling.
    per_topic:
        Texts written from each topic's latent, per language.
    max_test_texts:
        Smoke tests: average only the first test posts.
    overwrite:
        Replace a ``results.json`` already in ``output_dir``. Otherwise that is refused.
    """

    runs_dir: Path
    data_dir: Path
    output_dir: Path
    device: str | None = None
    seed: int = 0
    per_topic: int = 10
    max_test_texts: int | None = None
    overwrite: bool = False

    def __post_init__(self) -> None:
        for name in ("runs_dir", "data_dir", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        if not isinstance(self.per_topic, int) or isinstance(self.per_topic, bool) or self.per_topic <= 0:
            raise ValueError(f"per_topic must be a positive integer, got {self.per_topic!r}.")
        _require_optional_positive_int("max_test_texts", self.max_test_texts)
        refuse_protected_path(self.output_dir, protected_dirs=PROTECTED_DIRS)

    @property
    def is_partial(self) -> bool:
        """Whether a small-data option is set, so the numbers cannot match the paper's."""

        return self.max_test_texts is not None or self.per_topic != 10


def build_generation_parser() -> argparse.ArgumentParser:
    """Every generation setting as an option."""

    parser = argparse.ArgumentParser(description="Let a trained pair write in five languages.")
    parser.add_argument("--runs-dir", default="models/final_0.5b")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/generation")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-topic", type=int, default=10)
    parser.add_argument("--max-test-texts", type=int, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    return parser


def parse_generation_config(argv: list[str] | None = None) -> GenerationConfig:
    """Defaults, then ``--config FILE``, then the command line."""

    values = vars(parse_args_with_config(build_generation_parser(), argv))
    values.pop("config")
    return GenerationConfig(**values)
