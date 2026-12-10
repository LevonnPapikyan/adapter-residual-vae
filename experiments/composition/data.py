"""The data of Experiment 2: Amazon reviews in (genre, sentiment) cells, the two judges, and the alignment targets.

The data folder (``data/amazon`` in the configs) holds ``train.json``, ``val.json`` and ``test.json``, lists of
records with at least ``text``, ``genre`` and ``sentiment``, and ``judges.joblib``: the TF-IDF vectorizer and the
genre and sentiment classifiers that filtered the data and that score the generated reviews.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch


@dataclass(frozen=True)
class Judges:
    """The two TF-IDF classifiers. Their predictions are indices into ``genres`` and ``sentiments``."""

    genres: tuple[str, ...]
    sentiments: tuple[str, ...]
    vectorizer: Any
    genre: Any
    sentiment: Any

    def __call__(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The judged genre and sentiment of each text."""

        features = self.vectorizer.transform(list(texts))
        return self.genre.predict(features), self.sentiment.predict(features)


def load_judges(data_dir: str | Path) -> Judges:
    """``judges.joblib`` of a data folder."""

    saved = joblib.load(Path(data_dir) / "judges.joblib")
    return Judges(
        genres=tuple(saved["genres"]),
        sentiments=tuple(saved["sentiments"]),
        vectorizer=saved["vectorizer"],
        genre=saved["genre"],
        sentiment=saved["sentiment"],
    )


def read_split(data_dir: str | Path, name: str, *, limit: int | None = None, per_cell: int | None = None) -> list[dict]:
    """One split, in file order. ``per_cell`` keeps the first reviews of every (genre, sentiment) cell, ``limit`` the
    first reviews overall; both are for small runs and change nothing when unset."""

    items = json.loads((Path(data_dir) / f"{name}.json").read_text())
    if per_cell is not None:
        seen: dict[tuple[str, str], int] = {}
        kept = []
        for item in items:
            cell = (item["genre"], item["sentiment"])
            if seen.get(cell, 0) < per_cell:
                seen[cell] = seen.get(cell, 0) + 1
                kept.append(item)
        items = kept
    return items[:limit] if limit else items


@dataclass(frozen=True)
class Supervision:
    """Which reviews carry which alignment target: the indicators of the paper's multi-alignment objective.

    Attributes
    ----------
    genres, sentiments:
        The class names, in the order of the judges and of the latent coordinates.
    genre_target_on:
        The sentiment whose reviews carry a genre target (``"high"``: the 5-star column).
    sentiment_target_on:
        The genre whose reviews carry a sentiment target (``"Toys_and_Games"``: the Toys row).
    label_smoothing:
        ``e > 0`` puts ``1 - e`` on the true class and ``e / (K - 1)`` on each other class. A review outside a
        term's slice keeps an all-zero target there either way.
    """

    genres: tuple[str, ...]
    sentiments: tuple[str, ...]
    genre_target_on: str = "high"
    sentiment_target_on: str = "Toys_and_Games"
    label_smoothing: float = 0.0

    def __post_init__(self) -> None:
        if self.genre_target_on not in self.sentiments:
            raise ValueError(f"genre_target_on must be one of {self.sentiments}, got {self.genre_target_on!r}.")
        if self.sentiment_target_on not in self.genres:
            raise ValueError(f"sentiment_target_on must be one of {self.genres}, got {self.sentiment_target_on!r}.")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing!r}.")

    @property
    def num_genres(self) -> int:
        return len(self.genres)

    @property
    def num_sentiments(self) -> int:
        return len(self.sentiments)

    @property
    def genre_slice(self) -> int:
        """Index of the sentiment whose reviews carry the genre target."""

        return self.sentiments.index(self.genre_target_on)

    @property
    def sentiment_slice(self) -> int:
        """Index of the genre whose reviews carry the sentiment target."""

        return self.genres.index(self.sentiment_target_on)

    def labels(self, items: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Genre and sentiment indices of each review."""

        genre = np.array([self.genres.index(item["genre"]) for item in items], dtype=int)
        sentiment = np.array([self.sentiments.index(item["sentiment"]) for item in items], dtype=int)
        return genre, sentiment

    def has_target(self, item: dict) -> bool:
        """At least one alignment target: the review is in the genre slice or in the sentiment slice."""

        return item["sentiment"] == self.genre_target_on or item["genre"] == self.sentiment_target_on

    def targets(self, items: Sequence[dict]) -> torch.Tensor:
        """``[reviews, genres + sentiments]``: the genre target (zero outside its slice), then the sentiment target."""

        genre, sentiment = self.labels(items)
        ng, ns, e = self.num_genres, self.num_sentiments, self.label_smoothing
        target = torch.zeros(len(items), ng + ns)
        for i, (g, s) in enumerate(zip(genre, sentiment)):
            if s == self.genre_slice:
                target[i, :ng] = e / (ng - 1)
                target[i, g] = 1.0 - e
            if g == self.sentiment_slice:
                target[i, ng:] = e / (ns - 1)
                target[i, ng + s] = 1.0 - e
        return target
