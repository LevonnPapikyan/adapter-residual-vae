"""Train the genre and sentiment model of Experiment 2.

    python -m experiments.composition.train --config configs/paper/composition_delta.json

The loop, the optimizer groups, the warm-up cosine schedule and the choice of epoch (the lowest held-out loss) are
those of ``experiments.factorization.train``. Only the model, the data, the held-out loss, the per-epoch test scores
and the saved files differ; they are put in its place for the length of the run and restored afterwards.

- Training reviews: every review of ``train.json``, or with ``train_on = "labelled"`` only those with a target.
- Held-out loss (picks the epoch): on ``val.json``, reconstruction per token at ``z = mu`` plus ``lam`` times both
  alignments, each averaged as in training.
- After every epoch: the share of test reviews whose largest latent coordinate is their genre or sentiment, overall
  and on the reviews without that target.

The run's folder gets ``model.pt`` (the kept epoch's trained tensors), ``config.json`` (every setting, so that
``experiments.composition.evaluate`` can rebuild the model), ``history.json`` and ``test.json``.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch

from core.runs.io import write_json
from core.train.loop import resolve_device
from core.factorization.objective import alignment_to_teacher
from experiments.composition.config import CompositionSettings, parse_composition_train_config
from experiments.composition.data import Supervision, load_judges, read_split
from experiments.composition.model import GenreSentimentVAE
from experiments.factorization.config import TrainConfig
import experiments.factorization.train as train_module

BATCH = 32  # reviews per batch when scoring


def load_training_data(*, config: TrainConfig, rng: np.random.Generator, supervision: Supervision, train_on: str):
    """The training, held-out and test reviews. ``rng`` is unused: the held-out reviews are ``val.json``."""

    train = read_split(config.data_dir, "train", limit=config.max_train_texts)
    val = read_split(config.data_dir, "val", limit=config.max_test_docs)
    test = read_split(config.data_dir, "test", limit=config.max_test_docs)
    if train_on == "labelled":  # the reviews with no target are never shown, not even for the held-out loss
        train = [item for item in train if supervision.has_target(item)]
        val = [item for item in val if supervision.has_target(item)]
    theta = supervision.targets(train)
    ng = supervision.num_genres
    print(
        f"{len(train)} training reviews: genre target on {int((theta[:, :ng].sum(1) > 0).sum())}, sentiment target on "
        f"{int((theta[:, ng:].sum(1) > 0).sum())}; {len(val)} held out, {len(test)} test",
        flush=True,
    )
    return train_module.TrainingData(
        texts=[item["text"] for item in train],
        theta=theta,
        val_texts=[item["text"] for item in val],
        val_theta=supervision.targets(val),
        test_docs=SimpleNamespace(texts={"items": test}),
        theta_test=None,
    )


@torch.no_grad()
def held_out_loss(*, model: GenreSentimentVAE, texts: list[str], theta: torch.Tensor, align_mean: str) -> float:
    """Reconstruction per token at ``z = mu`` plus ``lam`` times both alignments, weighted as in training."""

    model.eval()
    ng = model.num_genres
    rec = align_genre = align_sentiment = 0.0
    for start in range(0, len(texts), BATCH):
        batch, target = texts[start : start + BATCH], theta[start : start + BATCH].to(model.device)
        moments = model.encode(texts=batch)
        align_genre += alignment_to_teacher(theta=target[:, :ng], mu=moments["mu_genre"]).sum().item()
        align_sentiment += alignment_to_teacher(theta=target[:, ng:], mu=moments["mu_sentiment"]).sum().item()
        reconstruction = model.decode_nll(z_genre=moments["mu_genre"], z_sentiment=moments["mu_sentiment"], texts=batch)
        rec += (reconstruction.nll / reconstruction.num_tokens).sum().item()
    model.train()
    n = len(texts)
    n_genre = max(1, int((theta[:, :ng].sum(1) > 0).sum())) if align_mean == "slice" else n
    n_sentiment = max(1, int((theta[:, ng:].sum(1) > 0).sum())) if align_mean == "slice" else n
    lam = model.config.objective.lam
    return rec / n + lam * (align_genre / n_genre + align_sentiment / n_sentiment)


@torch.no_grad()
def encode_all(model: GenreSentimentVAE, texts: list[str], *, batch_size: int = BATCH) -> dict[str, np.ndarray]:
    """The moments of both latents for every text, as float32 numpy arrays."""

    parts: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(texts), batch_size):
        for key, value in model.encode(texts=texts[start : start + batch_size]).items():
            parts.setdefault(key, []).append(value.float().cpu())
    return {key: torch.cat(value).numpy() for key, value in parts.items()}


@torch.no_grad()
def watch_test_scores(*, model: GenreSentimentVAE, docs: dict, theta_target: Any, supervision: Supervision) -> dict:
    """After every epoch: genre and sentiment read from the latents, overall and on the reviews without that target."""

    model.eval()
    items = docs["items"]
    genre, sentiment = supervision.labels(items)
    moments = encode_all(model, [item["text"] for item in items])
    model.train()
    genre_ok = moments["mu_genre"].argmax(1) == genre
    sentiment_ok = moments["mu_sentiment"].argmax(1) == sentiment
    return {
        "genre_right": round(float(genre_ok.mean()), 3),
        "genre_right_without_target": round(float(genre_ok[sentiment != supervision.genre_slice].mean()), 3),
        "sentiment_right": round(float(sentiment_ok.mean()), 3),
        "sentiment_right_without_target": round(float(sentiment_ok[genre != supervision.sentiment_slice].mean()), 3),
    }


def save_trained_model(*, model: GenreSentimentVAE, recipe: Any, history: list[dict], run_dir: Path, values: dict) -> None:
    """``model.pt`` (the trained tensors only), ``history.json`` and ``config.json``."""

    run_dir = Path(run_dir)
    weights = {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}
    torch.save({"weights": weights}, run_dir / "model.pt")
    write_json(run_dir / "history.json", history, indent=None)
    write_json(run_dir / "config.json", values)


@contextmanager
def _in_place(module: Any, replacements: dict[str, Any]) -> Iterator[None]:
    """Replace names of ``module`` for the length of the block, then put the originals back."""

    originals = {name: getattr(module, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(module, name, value)


def train(*, config: TrainConfig, settings: CompositionSettings, values: dict[str, Any]) -> train_module.TrainRunOutput:
    """Train one model into ``config.output_dir``."""

    judges = load_judges(config.data_dir)
    supervision = Supervision(
        genres=judges.genres,
        sentiments=judges.sentiments,
        genre_target_on=settings.genre_target_on,
        sentiment_target_on=settings.sentiment_target_on,
        label_smoothing=settings.label_smoothing,
    )
    replacements = {
        "TopicVAE": partial(
            GenreSentimentVAE,
            num_genres=supervision.num_genres,
            num_sentiments=supervision.num_sentiments,
            align_mean=settings.align_mean,
            sphere_tau=settings.sphere_tau,
        ),
        "load_training_data": partial(load_training_data, supervision=supervision, train_on=settings.train_on),
        "held_out_loss": partial(held_out_loss, align_mean=settings.align_mean),
        "watch_test_scores": partial(watch_test_scores, supervision=supervision),
        "save_trained_model": partial(save_trained_model, values=values),
    }
    with _in_place(train_module, replacements):
        return train_module.train_run(config=config)


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    config, settings, values = parse_composition_train_config(argv)
    print(f"device {resolve_device(config.device)}, torch {torch.__version__}; the model goes to {config.output_dir}")
    print(config.recipe)
    print(settings)
    train(config=config, settings=settings, values=values)


if __name__ == "__main__":
    main()
