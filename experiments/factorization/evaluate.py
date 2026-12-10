"""Score a trained pair: top topic and top k per language, and the language probe.

    python -m experiments.factorization.evaluate --config configs/paper/evaluation.json

Nothing is trained except the linear map of the frozen baseline. Writes ``results.json``
and ``environment.json`` (the GPU and versions) under ``output_dir``. An ``output_dir``
that already holds a ``results.json`` is refused unless ``--overwrite`` asks for it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any

import numpy as np
import torch

from core.analysis.encoding import topic_mixtures
from core.analysis.language_probe import language_score
from core.analysis.topic_score import majority_count, most_common_floor, topic_score, topk_counts
from core.factorization.checkpointing import LoadedRun, load_trained_run, recipe_to_saved_config
from core.factorization.config import TopicVAEConfig
from core.factorization.model import TopicVAE
from core.train.loop import resolve_device
from experiments.baselines.frozen_linear_map import fit_frozen_linear_map
from experiments.data.corpus import load_corpus
from experiments.data.paths import DataPaths
from experiments.data.teacher import LDATeacher
from experiments.data.translations import LANG_NAMES, LANGS, TranslatedTestSet, check_alignment, load_translations
from experiments.factorization.config import EvaluationConfig, parse_evaluation_config
from experiments.factorization.output import (
    LABEL_DELTA,
    LABEL_FROZEN,
    LABEL_H,
    LABEL_LDA,
    gpu_name,
    print_row,
    refuse_existing_results,
    write_environment,
    write_results,
)


@dataclass(frozen=True)
class EvaluationBundle:
    """Everything the scores read.

    Attributes
    ----------
    translated, teacher:
        The translated test set and the LDA teacher.
    train_texts:
        Training posts for the linear maps.
    target:
        The teacher on the English text: the answer in every language, ``[docs, topics]``.
    theta_train:
        The teacher on ``train_texts``.
    majority:
        Always answering the most common topic.
    runs:
        The two trained runs by their label in ``results.json``.
    frozen:
        Plain language model, no encoder LoRA: what it already knows.
    device:
        Where the models live.
    """

    config: EvaluationConfig
    translated: TranslatedTestSet
    teacher: LDATeacher
    train_texts: list[str]
    target: np.ndarray
    theta_train: np.ndarray
    majority: int
    runs: dict[str, LoadedRun]
    frozen: TopicVAE
    device: str

    @property
    def num_docs(self) -> int:
        """Documents per language."""

        return self.translated.num_docs


@dataclass(frozen=True)
class TopicScores:
    """Score 1: mixtures per predictor and language, and the counts."""

    thetas: dict[str, dict[str, np.ndarray]]
    scores: dict[str, dict[str, int]]


def load_evaluation_bundle(*, config: EvaluationConfig) -> EvaluationBundle:
    """Load the data, the teacher, and the three models, with the checks everything rests on."""

    paths = DataPaths(data_dir=config.data_dir)
    device = resolve_device(config.device)
    corpus = load_corpus(paths=paths)
    translated = load_translations(paths=paths)
    check_alignment(translated=translated, corpus=corpus)
    translated = translated.first(config.max_docs)
    train_texts = corpus.train_texts if config.max_train_texts is None else corpus.train_texts[: config.max_train_texts]
    print(f"{len(corpus.train_texts):,} training posts, {len(corpus.test_texts):,} test posts, {len(corpus.label_names)} newsgroups")
    print(
        f"translated test set: {translated.num_docs:,} documents x {len(LANGS)} languages; empty texts per language: "
        f"{ {lang: sum(not text.strip() for text in translated.texts[lang]) for lang in LANGS} }"
    )

    teacher = LDATeacher(paths=paths)
    target = teacher.theta(translated.texts["en"])
    theta_train = teacher.theta(train_texts)
    majority = majority_count(target=target)
    print(
        f"teacher: K = {teacher.num_topics}, vocabulary {len(teacher.vectorizer.get_feature_names_out()):,} words | "
        f"target {target.shape}, theta_train {theta_train.shape} | majority {majority}"
    )

    run_h = load_trained_run(run_dir=config.runs_dir / "h", device=device, encoder_max_tokens=config.encoder_max_tokens)
    run_delta = load_trained_run(run_dir=config.runs_dir / "delta", device=device, encoder_max_tokens=config.encoder_max_tokens)
    saved_h, saved_delta = recipe_to_saved_config(run_h.recipe), recipe_to_saved_config(run_delta.recipe)
    differ = {key for key, value in saved_h.items() if value != saved_delta[key]}
    if differ != {"mu_from"}:
        raise ValueError(f"The two models should differ in mu_from only, they differ in {differ}.")
    if run_h.recipe.model.base_model != config.base_model:
        raise ValueError(f"base_model is {config.base_model} but the models were trained on {run_h.recipe.model.base_model}.")
    frozen_config = TopicVAEConfig(
        base_model=config.base_model,
        train_encoder_lora=False,
        encoder_max_tokens=config.encoder_max_tokens or TopicVAEConfig().encoder_max_tokens,
    )
    frozen = TopicVAE(config=frozen_config).to(device).eval()
    print("settings shared by the two models:", {key: value for key, value in saved_h.items() if key != "mu_from"})
    return EvaluationBundle(
        config=config,
        translated=translated,
        teacher=teacher,
        train_texts=train_texts,
        target=target,
        theta_train=theta_train,
        majority=majority,
        runs={LABEL_H: run_h, LABEL_DELTA: run_delta},
        frozen=frozen,
        device=device,
    )


def score_topics(*, bundle: EvaluationBundle) -> TopicScores:
    """Score 1 for every predictor. The frozen map starts from random weights, so torch is seeded first."""

    config = bundle.config
    torch.manual_seed(config.seed)
    frozen_map = fit_frozen_linear_map(
        model=bundle.frozen,
        train_texts=bundle.train_texts,
        theta_train=bundle.theta_train,
        device=bundle.device,
        steps=config.linear_map_steps,
    )
    thetas: dict[str, dict[str, np.ndarray]] = {LABEL_LDA: {}, LABEL_FROZEN: {}, LABEL_H: {}, LABEL_DELTA: {}}
    for lang in LANGS:
        texts = bundle.translated.texts[lang]
        thetas[LABEL_LDA][lang] = bundle.teacher.theta(texts)
        thetas[LABEL_FROZEN][lang] = frozen_map.predict_texts(texts=texts)
        thetas[LABEL_H][lang] = topic_mixtures(model=bundle.runs[LABEL_H].model, texts=texts)
        thetas[LABEL_DELTA][lang] = topic_mixtures(model=bundle.runs[LABEL_DELTA].model, texts=texts)
        print(f"{LANG_NAMES[lang]:8s} " + ", ".join(f"{name} {per_lang[lang].shape}" for name, per_lang in thetas.items()), flush=True)
    for name, per_lang in thetas.items():
        for lang in LANGS:
            if per_lang[lang].shape != bundle.target.shape or not np.allclose(per_lang[lang].sum(1), 1, atol=1e-3):
                raise ValueError(f"{name} on {lang} is not a set of mixtures of shape {bundle.target.shape}.")

    scores = {
        name: {lang: topic_score(theta_pred=per_lang[lang], target=bundle.target) for lang in LANGS}
        for name, per_lang in thetas.items()
    }

    print()
    print_row(f"top topic right (of {bundle.num_docs:,})", [LANG_NAMES[lang] for lang in LANGS])
    print_row("always the most common topic", [bundle.majority] * len(LANGS))
    for name, per_lang in scores.items():
        print_row(name, [per_lang[lang] for lang in LANGS])
    print_row("Δh - h", [f"{scores[LABEL_DELTA][lang] - scores[LABEL_H][lang]:+d}" for lang in LANGS])
    return TopicScores(thetas=thetas, scores=scores)


def topk_tables(*, bundle: EvaluationBundle, topic_scores: TopicScores) -> dict[str, dict[str, list[int]]]:
    """The teacher's top topic within the top k, for the three learned predictors."""

    print(f"the teacher's θ puts a median {np.median(bundle.target.max(1)):.0%} of its mass on its top topic")
    return {
        name: {lang: topk_counts(theta_pred=topic_scores.thetas[name][lang], target=bundle.target) for lang in LANGS}
        for name in (LABEL_FROZEN, LABEL_H, LABEL_DELTA)
    }


def score_language(*, topic_scores: TopicScores) -> dict[str, float]:
    """Score 2 for the three learned predictors. Chance is 0.20; lower is better."""

    scores = {name: language_score(thetas=topic_scores.thetas[name]) for name in (LABEL_FROZEN, LABEL_H, LABEL_DELTA)}
    for name, value in scores.items():
        print(f"{name:26s} {value:.2f}")
    return scores


def assemble_results(
    *,
    bundle: EvaluationBundle,
    topic_scores: TopicScores,
    topk: dict[str, dict[str, list[int]]],
    lang_scores: dict[str, float],
) -> dict[str, Any]:
    """``results.json``: top topic per language, top k per language, the language probe, and the two floors."""

    return {
        "topic": topic_scores.scores,
        "topk": topk,
        "topk_floor": most_common_floor(target=bundle.target),
        "language": lang_scores,
        "majority": bundle.majority,
    }


def run_evaluation(*, config: EvaluationConfig) -> dict[str, Any]:
    """Every score. Returns the results."""

    output_dir = config.output_dir
    refuse_existing_results(output_dir=output_dir, overwrite=config.overwrite)
    bundle = load_evaluation_bundle(config=config)
    topic_scores = score_topics(bundle=bundle)
    topk = topk_tables(bundle=bundle, topic_scores=topic_scores)
    lang_scores = score_language(topic_scores=topic_scores)
    results = assemble_results(bundle=bundle, topic_scores=topic_scores, topk=topk, lang_scores=lang_scores)
    write_results(output_dir=output_dir, results=results)
    write_environment(output_dir=output_dir, device=bundle.device)
    return results


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers.utils import logging

    logging.disable_progress_bar()
    config = parse_evaluation_config(argv)
    print(f"device {resolve_device(config.device)} | gpu {gpu_name(resolve_device(config.device))} | torch {torch.__version__} | models from {config.runs_dir} | base {config.base_model} | outputs to {config.output_dir}")
    print(asdict(config))
    run_evaluation(config=config)


if __name__ == "__main__":
    main()
