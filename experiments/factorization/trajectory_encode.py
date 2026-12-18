"""The GPU part of the trajectory analysis: every checkpoint on the test texts, into the cache.

The test set is built as the run built it. Test texts are batched per language, as the
topic score of the evaluation does, and the posterior backbone runs in float32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from core.analysis.encoding import encoded_states, run_encoder_in_float32
from core.checkpoints.io import load_model_file
from core.factorization.checkpointing import list_checkpoints, load_checkpoint, recipe_from_saved_config
from core.factorization.config import TrainingRecipe
from core.factorization.model import TopicVAE
from core.runs.io import read_json
from core.train.loop import resolve_device
from experiments.data.corpus import load_corpus
from experiments.data.paths import DataPaths
from experiments.data.teacher import LDATeacher
from experiments.data.translations import LANG_NAMES, LANGS, check_alignment, load_translations
from experiments.factorization.config import TrainConfig, TrajectoryConfig
from experiments.factorization.train import load_training_data
from experiments.factorization.trajectory_cache import MODELS, TrajectoryPaths, file_md5, write_json_whole, write_npz

SPLIT_SETTINGS = ("teacher", "min_words", "val_frac", "seed")


def _read_recipe(run_dir: Path) -> TrainingRecipe:
    return recipe_from_saved_config(load_model_file(run_dir / "model.pt", map_location="cpu").config)[0]


def _encode_test(*, model: TopicVAE, texts: dict[str, list[str]], batch_size: int) -> np.ndarray:
    return np.concatenate([encoded_states(model=model, texts=texts[lang], batch_size=batch_size).mu for lang in LANGS])


def _write_labels(*, config: TrajectoryConfig, paths: TrajectoryPaths, recipe: TrainingRecipe) -> dict[str, list[str]]:
    """Write who each row is and the teacher's answers. Returns the test texts."""

    data_paths = DataPaths(data_dir=config.data_dir)
    check_alignment(translated=load_translations(paths=data_paths), corpus=load_corpus(paths=data_paths))
    train_config = TrainConfig(
        recipe=recipe,
        data_dir=config.data_dir,
        output_dir=config.runs_dir / "not_written",
        max_train_texts=config.max_train_texts,
        max_test_docs=config.max_docs,
    )
    data = load_training_data(config=train_config, rng=np.random.default_rng(recipe.seed))  # the generator seed_run returns
    teacher = LDATeacher(paths=data_paths, name=recipe.teacher)
    target = data.theta_test
    num_docs = len(target)
    write_npz(
        paths.labels_npz,
        text_lang=np.repeat(np.arange(len(LANGS)), num_docs),
        text_doc=np.tile(np.arange(num_docs), len(LANGS)),
        topic=np.tile(target.argmax(1), len(LANGS)),
        target=target,
    )
    write_json_whole(
        paths.labels_json,
        {
            "langs": list(LANGS),
            "lang_names": [LANG_NAMES[lang] for lang in LANGS],
            "num_docs": num_docs,
            "topic_names": [f"{k}: {' '.join(words.split()[:2])}" for k, words in enumerate(teacher.top_words(2))],
            "encoder_max_tokens": recipe.model.encoder_max_tokens,
        },
    )
    print(f"{num_docs} test documents x {len(LANGS)} languages", flush=True)
    return data.test_docs.texts


def _write_run(*, config: TrajectoryConfig, paths: TrajectoryPaths, model: str, checkpoints: dict[int, Path]) -> None:
    """The run's steps, the step training kept, and the md5 of each checkpoint."""

    kept = min(read_json(config.runs_dir / model / "test.json")[1:], key=lambda row: row["val"])
    write_json_whole(
        paths.run_json(model),
        {
            "steps": list(checkpoints),
            "final_step": list(checkpoints)[-1],
            "kept_step": kept["step"],
            "kept_epoch": kept["epoch"],
            "checkpoint_md5": {str(step): file_md5(path) for step, path in checkpoints.items()},
        },
    )


def _cached_is_current(*, path: Path, md5: str, num_docs: int) -> bool:
    if not path.exists():
        return False
    with np.load(path) as cached:
        return str(cached["checkpoint_md5"]) == md5 and len(cached["mu"]) == num_docs * len(LANGS)


def encode_run(*, config: TrajectoryConfig, paths: TrajectoryPaths, model_name: str, test_texts: dict[str, list[str]], device: str) -> None:
    """Every checkpoint of one run that the cache does not hold yet."""

    run_dir = config.runs_dir / model_name
    checkpoints = list_checkpoints(run_dir=run_dir)
    if not checkpoints:
        raise FileNotFoundError(f"{run_dir} holds no checkpoints; train it with checkpoint_steps first.")
    recipe = _read_recipe(run_dir)
    _write_run(config=config, paths=paths, model=model_name, checkpoints=checkpoints)
    md5 = {step: file_md5(path) for step, path in checkpoints.items()}
    num_docs = len(test_texts[LANGS[0]])
    pending = [step for step in checkpoints if not _cached_is_current(path=paths.states(model_name, step), md5=md5[step], num_docs=num_docs)]
    if not pending:
        return
    model = TopicVAE(config=recipe.model).to(device).eval()
    run_encoder_in_float32(model)
    for step in pending:
        load_checkpoint(model=model, path=checkpoints[step])
        mu = _encode_test(model=model, texts=test_texts, batch_size=config.batch_size)
        write_npz(paths.states(model_name, step), checkpoint_md5=np.array(md5[step]), mu=mu)
        print(f"{model_name} step {step}: encoded", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def encode_everything(*, config: TrajectoryConfig, paths: TrajectoryPaths) -> None:
    """Labels, then every checkpoint of both runs."""

    device = resolve_device(config.device)
    print(f"device {device}, gpu {torch.cuda.get_device_name(0) if device == 'cuda' else None}, torch {torch.__version__}", flush=True)
    recipes = {model: _read_recipe(config.runs_dir / model) for model in MODELS}
    if any(getattr(recipes["h"], name) != getattr(recipes["delta"], name) for name in SPLIT_SETTINGS):
        raise ValueError(f"The two runs should share {SPLIT_SETTINGS}, so that they share one test set.")
    test_texts = _write_labels(config=config, paths=paths, recipe=recipes["h"])
    for model_name in MODELS:
        encode_run(config=config, paths=paths, model_name=model_name, test_texts=test_texts, device=device)
