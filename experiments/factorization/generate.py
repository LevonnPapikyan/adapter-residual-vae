"""Cross-lingual generation from the decoder (Table 1): the English-only pair writes in five languages.

    python -m experiments.factorization.generate --config configs/paper/generation.json

Saved weights only; nothing is trained. For each LDA topic the latent is the mean of the sampled z of the English test
posts whose top LDA topic it is. From that mean the decoder writes ``per_topic`` texts of 96 new tokens per language:
from the latent alone, and after a short cue placed after the latent's prefix ("The text is about", "Der Text handelt
von", ...). The cue names no topic and is not part of the text. A text's language is read from its Chinese characters
or its most frequent stopwords. Each text is translated back to English (Marian opus-mt-xx-en, sentence by sentence,
greedy) and read by the English LDA: Top-1 when the topic it was written from is the LDA's top topic, Top-3 when it is
among its three most likely topics.

The paper's English row is the latent alone. English after the English cue is written and scored as well but not
reported; the cues run in this order so that the random draws are those of the paper's runs. Each model is seeded with
``seed`` right after it is loaded, so the two models write as they would in separate runs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import os
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import torch

from core.factorization.checkpointing import load_trained_run
from core.factorization.model import TopicVAE
from core.factorization.posterior import sample_z
from core.runs.io import write_json
from core.train.loop import resolve_device
from experiments.data.corpus import load_corpus
from experiments.data.paths import DataPaths
from experiments.data.teacher import LDATeacher
from experiments.factorization.config import GenerationConfig, parse_generation_config
from experiments.factorization.output import gpu_name, refuse_existing_results, write_environment, write_results

MODELS = ("h", "delta")  # the two folders of runs_dir
BATCH_SIZE = 32
NEW_TOKENS = 96
TOP_K = 3

# What follows the latent's prefix: nothing ("none", the paper's English row) or a cue in the language asked for.
CUES: dict[str, str | None] = {
    "none": None,
    "en": " The text is about",
    "de": " Der Text handelt von",
    "fr": " Le texte parle de",
    "es": " El texto trata sobre",
    "zh": " 这篇文章是关于",
}
LANGUAGE_OF = {"none": "en", "en": "en", "de": "de", "fr": "fr", "es": "es", "zh": "zh"}

CJK = re.compile("[\u4e00-\u9fff]")
LATIN = re.compile("[A-Za-z\u00c0-\u00ff]")
WORD = re.compile("[a-z\u00e0-\u00ff]+")
STOPWORDS = {
    "en": {"the", "and", "of", "to", "is", "that", "it", "for", "you", "was", "with", "this", "are", "have", "not", "be"},
    "de": {"der", "das", "und", "ist", "nicht", "ich", "zu", "den", "ein", "eine", "mit", "auf", "für", "sich", "von", "dem", "auch"},
    "fr": {"le", "les", "et", "est", "une", "pas", "pour", "dans", "je", "vous", "qui", "ce", "sur", "au", "avec", "sont", "il"},
    "es": {"el", "los", "las", "y", "una", "por", "para", "con", "lo", "del", "como", "más", "pero", "su", "al"},
}


def detect_language(text: str) -> str:
    """``zh`` when most letters are Chinese characters, else the language whose stopwords appear most; ``other`` if none."""

    cjk, latin = len(CJK.findall(text)), len(LATIN.findall(text))
    if cjk + latin == 0:
        return "other"
    if cjk / (cjk + latin) > 0.5:
        return "zh"
    words = Counter(WORD.findall(text.lower()))
    hits = {lang: sum(words[word] for word in stop) for lang, stop in STOPWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else "other"


def sentences(text: str, max_words: int = 60) -> list[str]:
    """Sentences, long ones cut into pieces of at most ``max_words`` words; text without spaces (Chinese) by characters."""

    out = []
    for sentence in re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s*", text):
        if not sentence.strip():
            continue
        words = sentence.split()
        if len(words) <= 1 and len(sentence) > 4 * max_words:
            out += [sentence[i : i + 4 * max_words] for i in range(0, len(sentence), 4 * max_words)]
        else:
            out += [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]
    return out


@torch.no_grad()
def to_english(texts: Sequence[str], *, lang: str, device: str, batch_size: int = 48) -> list[str]:
    """Marian opus-mt-{lang}-en, sentence by sentence, greedy; the sentences of a text joined again."""

    from transformers import MarianMTModel, MarianTokenizer

    name = f"Helsinki-NLP/opus-mt-{lang}-en"
    tokenizer = MarianTokenizer.from_pretrained(name)
    marian = MarianMTModel.from_pretrained(name).to(device).eval()
    pieces, owner = [], []
    for i, text in enumerate(texts):
        for sentence in sentences(text):
            pieces.append(sentence)
            owner.append(i)
    translated = [""] * len(pieces)
    for start in range(0, len(pieces), batch_size):
        batch = tokenizer(pieces[start : start + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        output = marian.generate(**batch, max_new_tokens=256, num_beams=1)
        for j, sentence in enumerate(tokenizer.batch_decode(output, skip_special_tokens=True)):
            translated[start + j] = sentence
    joined: list[list[str]] = [[] for _ in texts]
    for i, sentence in zip(owner, translated):
        joined[i].append(sentence)
    del marian
    return [" ".join(parts) for parts in joined]


@torch.no_grad()
def topic_latents(*, model: TopicVAE, texts: Sequence[str], topics: np.ndarray, num_topics: int) -> torch.Tensor:
    """``[num_topics, K]``: for each topic, the mean sampled z of the texts whose top LDA topic it is."""

    samples = []
    for start in range(0, len(texts), BATCH_SIZE):
        posterior = model.posterior(texts=texts[start : start + BATCH_SIZE])
        samples.append(sample_z(mu=posterior.mu, logvar=posterior.logvar).cpu())
    z = torch.cat(samples)
    return torch.stack([z[topics == k].mean(0) for k in range(num_topics)])


@torch.no_grad()
def write(*, model: TopicVAE, z: torch.Tensor, cue: str | None) -> list[str]:
    """Texts sampled after ``[prefix(z), cue]`` with top-k 50, as ``write_from_z``; only the new tokens."""

    prefix = model.z_to_prefix(z.to(model.device))[:, None].to(torch.bfloat16)
    if cue is not None:
        ids = model.tokenizer(cue, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        cue_embeddings = model.generator.get_input_embeddings()(ids).to(torch.bfloat16).repeat(len(z), 1, 1)
        prefix = torch.cat([prefix, cue_embeddings], 1)
    output = model.generator.generate(
        inputs_embeds=prefix,
        attention_mask=torch.ones(prefix.shape[:2], device=model.device, dtype=torch.long),
        max_new_tokens=NEW_TOKENS,
        do_sample=True,
        top_k=50,
        pad_token_id=model.tokenizer.eos_token_id,
    )
    return model.tokenizer.batch_decode(output, skip_special_tokens=True)


def write_all(
    *,
    run_dir: Path,
    mu_from: str,
    seed: int,
    device: str,
    test_texts: Sequence[str],
    test_topics: np.ndarray,
    num_topics: int,
    asked: np.ndarray,
) -> dict[str, list[str]]:
    """Load one model and write the texts of every cue, ``asked[i]`` being the topic of text ``i``."""

    run = load_trained_run(run_dir=run_dir, device=device)
    if run.recipe.model.mu_from != mu_from:
        raise ValueError(f"{run_dir} reads mu from {run.recipe.model.mu_from!r}, not {mu_from!r}.")
    model = run.model
    torch.manual_seed(seed)  # the sampled latents, then the decoder's sampling
    z = topic_latents(model=model, texts=test_texts, topics=test_topics, num_topics=num_topics)
    written = {}
    for name, cue in CUES.items():
        texts: list[str] = []
        for start in range(0, len(asked), BATCH_SIZE):
            texts += write(model=model, z=z[asked[start : start + BATCH_SIZE]], cue=cue)
        written[name] = texts
        print(f"{mu_from}: wrote {len(texts)} texts, cue {name}", flush=True)
    del run, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return written


def score(
    *,
    written: dict[str, list[str]],
    teacher: LDATeacher,
    asked: np.ndarray,
    per_topic: int,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[str]]]:
    """Per cue: Top-1, Top-3 and the texts in the asked language, each out of all texts; one sample per topic."""

    results, samples, in_english = {}, {}, {}
    for name, texts in written.items():
        lang = LANGUAGE_OF[name]
        english = list(texts) if lang == "en" else to_english(texts, lang=lang, device=device)
        theta = np.asarray(teacher.theta(english))
        top = theta.argmax(1)
        top_k = np.argsort(-theta, 1)[:, :TOP_K]
        right = top == asked
        right_k = (top_k == asked[:, None]).any(1)
        languages = Counter(detect_language(text) for text in texts)
        results[name] = {
            "language": lang,
            "top1": int(right.sum()),
            f"top{TOP_K}": int(right_k.sum()),
            "in_language": languages[lang],
            "languages": dict(languages),
            "top1_per_topic": {int(k): int(right[asked == k].sum()) for k in np.unique(asked)},
            "out_of": len(texts),
        }
        samples[name] = [
            {"topic": int(asked[i]), "written": texts[i], "in_english": english[i], "lda_topic": int(top[i]), f"lda_top{TOP_K}": top_k[i].tolist()}
            for i in range(0, len(texts), per_topic)
        ]
        in_english[name] = english
        print(f"  {name:5s} Top-1 {right.sum():4d}  Top-{TOP_K} {right_k.sum():4d}  in {lang} {languages[lang]:4d}  of {len(texts)}", flush=True)
    return results, samples, in_english


def run_generation(*, config: GenerationConfig) -> dict[str, Any]:
    """Both models write and are scored. Returns the results."""

    refuse_existing_results(output_dir=config.output_dir, overwrite=config.overwrite)
    device = resolve_device(config.device)
    paths = DataPaths(data_dir=config.data_dir)
    corpus = load_corpus(paths=paths)
    teacher = LDATeacher(paths=paths)
    test_texts = corpus.test_texts if config.max_test_texts is None else corpus.test_texts[: config.max_test_texts]
    test_topics = np.asarray(teacher.theta(test_texts)).argmax(1)
    empty = sorted(set(range(teacher.num_topics)) - set(test_topics.tolist()))
    if empty:
        raise ValueError(f"No test post has top topic {empty}; average over more posts (max_test_texts).")
    asked = np.repeat(np.arange(teacher.num_topics), config.per_topic)
    print(f"{len(test_texts):,} test posts for the topic means; {len(asked)} texts per cue", flush=True)

    scores, samples, written_all = {}, {}, {"asked_topic": asked.tolist()}
    for mu_from in MODELS:
        written = write_all(
            run_dir=config.runs_dir / mu_from,
            mu_from=mu_from,
            seed=config.seed,
            device=device,
            test_texts=test_texts,
            test_topics=test_topics,
            num_topics=teacher.num_topics,
            asked=asked,
        )
        scores[mu_from], samples[mu_from], in_english = score(
            written=written, teacher=teacher, asked=asked, per_topic=config.per_topic, device=device
        )
        written_all[mu_from] = {"written": written, "in_english": in_english}

    results = {
        "runs_dir": str(config.runs_dir),
        "seed": config.seed,
        "partial": config.is_partial,
        "test_texts": len(test_texts),
        "per_topic": config.per_topic,
        "new_tokens": NEW_TOKENS,
        "cues": CUES,
        "topic_words": teacher.top_words(3),
        "models": scores,
    }
    write_results(output_dir=config.output_dir, results=results)
    write_json(config.output_dir / "samples.json", samples, indent=1)
    write_json(config.output_dir / "written.json", written_all, indent=None)
    write_environment(output_dir=config.output_dir, device=device)
    return results


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers.utils import logging

    logging.disable_progress_bar()
    config = parse_generation_config(argv)
    device = resolve_device(config.device)
    print(f"device {device} | gpu {gpu_name(device)} | torch {torch.__version__} | models from {config.runs_dir} | outputs to {config.output_dir}")
    print(asdict(config))
    run_generation(config=config)


if __name__ == "__main__":
    main()
