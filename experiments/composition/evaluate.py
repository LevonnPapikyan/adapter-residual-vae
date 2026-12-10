"""Score a trained genre and sentiment model: the numbers of Experiment 2.

    python -m experiments.composition.evaluate --config configs/paper/composition_evaluation_delta.json

On the test reviews (``test.json``), with the two judges of the data folder:

- generation: for every (genre, sentiment) cell, ``texts_per_cell`` reviews are written from the genre's mean
  ``mu_g`` and the sentiment's mean ``mu_s`` (means over the test reviews of that genre, and of that sentiment),
  and the judges read them: genre right, sentiment right, both right.
- regions: genre accuracy on the sentiment-target row (Toys) and sentiment accuracy on the genre-target column
  (5 stars), the overlap of the two supervisions, with joint accuracy on their union; the same three scores
  outside the overlap; and joint accuracy on all cells.

Writes ``scores.json``, ``samples.json`` (three written reviews per cell) and ``features.npz`` (the latent means
of the test reviews with their labels) into ``output_dir``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from core.runs.io import write_json
from core.train.loop import resolve_device
from experiments.composition.config import (
    CompositionEvaluationConfig,
    SavedRun,
    load_run_config,
    parse_composition_evaluation_config,
    settings_as_dict,
)
from experiments.composition.data import Judges, Supervision, load_judges, read_split
from experiments.composition.model import GenreSentimentVAE, to_sphere_np
from experiments.composition.train import encode_all



def load_model(*, run_dir: Path, saved: SavedRun, supervision: Supervision, device: torch.device) -> GenreSentimentVAE:
    """The trained model of ``run_dir``, in eval mode."""

    model = GenreSentimentVAE(
        config=saved.recipe.model,
        num_genres=supervision.num_genres,
        num_sentiments=supervision.num_sentiments,
        align_mean=saved.settings.align_mean,
        sphere_tau=saved.settings.sphere_tau,
    )
    weights = torch.load(run_dir / "model.pt", map_location="cpu")["weights"]
    result = model.load_state_dict(weights, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Unknown saved tensors: {result.unexpected_keys[:5]}")
    trained = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing = sorted(trained - set(weights))
    if missing:
        raise ValueError(f"{run_dir / 'model.pt'} lacks trained tensors: {missing[:5]}")
    return model.to(device).eval()


def write_all(model: GenreSentimentVAE, z_genre: np.ndarray, z_sentiment: np.ndarray, *, max_new_tokens: int, batch_size: int = 64) -> list[str]:
    """Reviews written from each row of ``(z_genre, z_sentiment)``."""

    written: list[str] = []
    for start in range(0, len(z_genre), batch_size):
        written += model.write(
            z_genre=torch.tensor(z_genre[start : start + batch_size]),
            z_sentiment=torch.tensor(z_sentiment[start : start + batch_size]),
            max_new_tokens=max_new_tokens,
        )
    return written


def region_scores(*, grid: dict[str, dict[str, float]], supervision: Supervision) -> dict[str, dict[str, float]]:
    """The paper's table from the per-cell generation scores.

    ``overlap``: genre on the sentiment-target row, sentiment on the genre-target column, joint on their union.
    ``outside``: genre on the other rows, sentiment on the other columns, joint on the cells in neither.
    ``all``: joint on every cell.
    """

    row, column = supervision.sentiment_target_on, supervision.genre_target_on
    in_union = lambda g, s: g == row or s == column  # noqa: E731

    def mean(metric: str, keep) -> float:
        values = [grid[cell_name(g, s)][metric] for g in supervision.genres for s in supervision.sentiments if keep(g, s)]
        return round(float(np.mean(values)), 4)

    return {
        "overlap": {
            "genre": mean("genre_right", lambda g, s: g == row),
            "sentiment": mean("sentiment_right", lambda g, s: s == column),
            "joint": mean("both_right", in_union),
        },
        "outside": {
            "genre": mean("genre_right", lambda g, s: g != row),
            "sentiment": mean("sentiment_right", lambda g, s: s != column),
            "joint": mean("both_right", lambda g, s: not in_union(g, s)),
        },
        "all": {"joint": mean("both_right", lambda g, s: True)},
    }


def cell_name(genre: str, sentiment: str) -> str:
    return f"{genre} | {sentiment}"


def evaluate(config: CompositionEvaluationConfig) -> dict:
    """Every score of the module docstring; writes the three files and returns ``scores.json``'s content."""

    output_dir = config.output_dir
    if (output_dir / "scores.json").exists() and not config.overwrite:
        raise FileExistsError(f"{output_dir / 'scores.json'} exists; pass --overwrite or choose another output_dir.")
    saved = load_run_config(config.run_dir)
    settings = saved.settings
    data_dir = config.data_dir or saved.data_dir
    judges: Judges = load_judges(data_dir)
    supervision = Supervision(
        genres=judges.genres,
        sentiments=judges.sentiments,
        genre_target_on=settings.genre_target_on,
        sentiment_target_on=settings.sentiment_target_on,
        label_smoothing=settings.label_smoothing,
    )
    device = resolve_device(config.device)
    model = load_model(run_dir=config.run_dir, saved=saved, supervision=supervision, device=device)
    torch.manual_seed(config.seed)

    test = read_split(data_dir, "test", per_cell=config.max_test_per_cell)
    genre, sentiment = supervision.labels(test)
    moments = encode_all(model, [item["text"] for item in test], batch_size=config.batch_size)
    mu_g, mu_s = moments["mu_genre"], moments["mu_sentiment"]
    genres, sentiments = supervision.genres, supervision.sentiments
    cells = [(g, s) for g in range(len(genres)) for s in range(len(sentiments))]
    results: dict = {
        "run_dir": str(config.run_dir),
        "mu_from": saved.recipe.model.mu_from,
        "seed": saved.recipe.seed,
        "settings": settings_as_dict(settings),
        "partial": config.is_partial,
        "genres": list(genres),
        "sentiments": list(sentiments),
        "test_reviews": len(test),
    }

    # generation grid: each genre's mean mu_g with each sentiment's mean mu_s
    tau = settings.sphere_tau
    genre_center = to_sphere_np(np.stack([mu_g[genre == g].mean(0) for g in range(len(genres))]), tau=tau)
    sentiment_center = to_sphere_np(np.stack([mu_s[sentiment == s].mean(0) for s in range(len(sentiments))]), tau=tau)
    asked = np.array([c for c in cells for _ in range(config.texts_per_cell)])
    written = write_all(model, genre_center[asked[:, 0]], sentiment_center[asked[:, 1]], max_new_tokens=config.generation_max_new_tokens)
    wg, ws = judges(written)
    grid: dict[str, dict] = {}
    samples: dict[str, list] = {}
    for g, s in cells:
        m = (asked[:, 0] == g) & (asked[:, 1] == s)
        name = cell_name(genres[g], sentiments[s])
        grid[name] = {
            "genre_right": round(float((wg[m] == g).mean()), 3),
            "sentiment_right": round(float((ws[m] == s).mean()), 3),
            "both_right": round(float(((wg[m] == g) & (ws[m] == s)).mean()), 3),
            "texts": int(m.sum()),
        }
        samples[name] = [{"written": written[i], "judged": [genres[wg[i]], sentiments[ws[i]]]} for i in np.flatnonzero(m)[:3]]
    results["generation_per_cell"] = grid
    results["regions"] = region_scores(grid=grid, supervision=supervision)
    print("regions", json.dumps(results["regions"]), flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "scores.json", results)
    write_json(output_dir / "samples.json", samples)
    np.savez_compressed(output_dir / "features.npz", mu_genre=mu_g, mu_sentiment=mu_s, genre=genre, sentiment=sentiment)
    print("wrote", output_dir / "scores.json", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    evaluate(parse_composition_evaluation_config(argv))


if __name__ == "__main__":
    main()
