"""The CPU part of the trajectory analysis: scores and t-SNE maps from the cached states.

Nothing here loads a model, so all of it runs without a GPU. A map is reused only when it
records the md5s of the checkpoints its states came from, so a later retrain cannot leave
an old map in place.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np

from core.analysis.representation import TextIndex
from core.analysis.topic_score import majority_count
from core.analysis.trajectory import checkpoint_row, effective_perplexity, is_constant, nearest_saved_steps, tsne_map
from core.runs.io import read_json
from experiments.factorization.config import TrajectoryConfig
from experiments.factorization.trajectory_cache import MODELS, TrajectoryPaths, write_json_whole, write_npz


@dataclass(frozen=True)
class Labels:
    """Who each row of the cached arrays is. See ``trajectory_encode.py``."""

    index: TextIndex
    langs: list[str]
    target: np.ndarray
    meta: dict[str, Any]


def load_labels(paths: TrajectoryPaths) -> Labels:
    """The labels from the cache; a clear error when nothing has been encoded yet."""

    if not paths.labels_npz.exists():
        raise FileNotFoundError(f"{paths.labels_npz} does not exist; run this without --from-cache first, on a GPU.")
    meta = read_json(paths.labels_json)
    with np.load(paths.labels_npz) as saved:
        target = saved["target"]
    return Labels(index=TextIndex(num_langs=len(meta["langs"]), num_docs=meta["num_docs"]), langs=meta["langs"], target=target, meta=meta)


def _row(*, paths: TrajectoryPaths, labels: Labels, model: str, step: int) -> dict[str, Any]:
    with np.load(paths.states(model, step)) as states:
        row = checkpoint_row(mu=states["mu"], target=labels.target, index=labels.index, langs=labels.langs)
    print(f"{model} step {step}: topic {row['topic']}, probe {row['language_probe']}", flush=True)
    return row


def build_results(*, config: TrajectoryConfig, paths: TrajectoryPaths) -> dict[str, Any]:
    """``results.json``: every number, from the cached states."""

    labels = load_labels(paths)
    models: dict[str, Any] = {}
    for model in MODELS:
        run = read_json(paths.run_json(model))
        entry = {key: run[key] for key in ("steps", "final_step", "kept_step", "kept_epoch")}
        entry["rows"] = {str(step): _row(paths=paths, labels=labels, model=model, step=step) for step in run["steps"]}
        models[model] = entry
    num_points = labels.index.num_langs * labels.index.num_docs
    results = {
        "documents": {"test": f"{labels.index.num_docs:,} test documents x {labels.index.num_langs} languages", **labels.meta},
        "partial": config.is_partial,
        "majority": majority_count(target=labels.target),
        "tsne": {
            "perplexity": effective_perplexity(num_points=num_points, requested=config.tsne_perplexity),
            "seed": config.tsne_seed,
            "pca_dims": config.pca_dims,
            "init": "pca",
        },
        "map_steps_wanted": list(config.map_steps),
        "models": models,
    }
    write_json_whole(paths.results, results)
    print(f"wrote {paths.results}", flush=True)
    return results


def _map_source(*, paths: TrajectoryPaths, model: str, steps: list[int]) -> str:
    """Which checkpoints a map comes from, as text to store in it and compare."""

    md5 = read_json(paths.run_json(model)).get("checkpoint_md5", {})
    return json.dumps({str(step): md5.get(str(step)) for step in steps}, sort_keys=True)


def _map(*, paths: TrajectoryPaths, config: TrajectoryConfig, labels: Labels, model: str, steps: list[int]) -> None:
    """t-SNE coordinates of mu at each step. A blank panel is NaN."""

    path = paths.maps(model)
    source = _map_source(paths=paths, model=model, steps=steps)
    if path.exists():
        with np.load(path) as saved:
            if saved["steps"].tolist() == steps and "source" in saved.files and str(saved["source"]) == source:
                return
    num_points = labels.index.num_langs * labels.index.num_docs
    perplexity = effective_perplexity(num_points=num_points, requested=config.tsne_perplexity)
    tsne = np.full((len(steps), num_points, 2), np.nan)
    for i, step in enumerate(steps):
        with np.load(paths.states(model, step)) as states:
            mu = states["mu"]
        if is_constant(mu) or (step == 0 and model == "delta"):  # step 0 of the Delta h model has no signal, whatever the rounding
            continue
        tsne[i] = tsne_map(features=mu, perplexity=perplexity, seed=config.tsne_seed, pca_dims=config.pca_dims)
        print(f"map {model} step {step}: done", flush=True)
    write_npz(path, steps=np.array(steps), tsne=tsne, source=np.array(source))


def build_maps(*, config: TrajectoryConfig, paths: TrajectoryPaths) -> None:
    """The t-SNE maps of mu of both runs, at the saved steps nearest ``map_steps``."""

    labels = load_labels(paths)
    for model in MODELS:
        steps = nearest_saved_steps(wanted=config.map_steps, saved=read_json(paths.run_json(model))["steps"])
        _map(paths=paths, config=config, labels=labels, model=model, steps=steps)
