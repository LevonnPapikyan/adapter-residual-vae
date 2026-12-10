"""How one checkpoint scores, and where its texts sit on a t-SNE map.

At step 0 of the Delta h model every LoRA B is 0, so Delta h is 0 and mu is the same for
every text. Such a mu gets no language probe and no map: ``None`` and NaN, never a number
made of noise.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.manifold import TSNE
import torch

from core.analysis.language_probe import language_score
from core.analysis.representation import TextIndex
from core.analysis.topic_score import topic_score


def is_constant(features: np.ndarray) -> bool:
    """Whether every row is the same."""

    return bool(np.ptp(features, axis=0).max() == 0)


def theta_from_mu(mu: np.ndarray) -> np.ndarray:
    """``theta_hat = softmax(mu)``, in the float format of ``mu``, as the evaluation computes it."""

    return torch.softmax(torch.from_numpy(mu), -1).numpy()


def per_language(*, features: np.ndarray, index: TextIndex, langs: Sequence[str]) -> dict[str, np.ndarray]:
    """Split a stacked ``[num_langs * num_docs, ...]`` array into its language blocks."""

    return {lang: features[j * index.num_docs : (j + 1) * index.num_docs] for j, lang in enumerate(langs)}


def checkpoint_row(*, mu: np.ndarray, target: np.ndarray, index: TextIndex, langs: Sequence[str]) -> dict[str, object]:
    """Top topic per language and the language probe of one checkpoint, on the stacked test texts."""

    thetas = per_language(features=theta_from_mu(mu), index=index, langs=langs)
    return {
        "topic": {lang: topic_score(theta_pred=thetas[lang], target=target) for lang in langs},
        "language_probe": None if is_constant(mu) else language_score(thetas=thetas),
    }


def pca_basis(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean, and the principal directions as rows."""

    features = features.astype(np.float64)
    mean = features.mean(0)
    _, _, components = np.linalg.svd(features - mean, full_matrices=False)
    return mean, components


def project(features: np.ndarray, *, mean: np.ndarray, components: np.ndarray, dims: int = 2) -> np.ndarray:
    """Coordinates of ``features`` on the first ``dims`` directions of a basis."""

    return (features.astype(np.float64) - mean) @ components[:dims].T


def effective_perplexity(*, num_points: int, requested: float) -> float:
    """The requested perplexity, or a third of the points when there are too few (smoke tests)."""

    return float(min(requested, max(1.0, (num_points - 1) / 3)))


def tsne_map(*, features: np.ndarray, perplexity: float, seed: int, pca_dims: int) -> np.ndarray:
    """t-SNE on the first PCA features, from a PCA start. Axes and distances are not comparable between calls."""

    mean, components = pca_basis(features)
    reduced = project(features, mean=mean, components=components, dims=pca_dims)
    return TSNE(n_components=2, init="pca", perplexity=perplexity, random_state=seed).fit_transform(reduced)


def nearest_saved_steps(*, wanted: Sequence[int], saved: Sequence[int]) -> list[int]:
    """The saved step nearest each wanted one, the lower on a tie, without repeats, in order."""

    return sorted({min(saved, key=lambda step: (abs(step - target), step)) for target in wanted})
