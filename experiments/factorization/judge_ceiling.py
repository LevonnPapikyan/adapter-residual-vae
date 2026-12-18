"""The LDA judge on the real posts behind the generation's latents: the 81.5% quoted with Table 1.

    python -m experiments.factorization.judge_ceiling --output-dir outputs/generation

Each topic's latent in ``generate`` is the mean over the English test posts whose top LDA topic it is. Here those posts
are judged themselves, cut to their first 96 Qwen tokens since each written text has 96: right when their topic is
still the LDA's top topic (Top-1) or among its three most likely topics (Top-3). As in Table 1, every topic weighs the
same: the score is the mean over topics of the share of that topic's posts judged right. Whole posts would be right by
construction. No trained model is loaded, so no GPU is needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.runs.io import parse_args_with_config, refuse_protected_path, write_json
from experiments.data.corpus import load_corpus
from experiments.data.paths import PROTECTED_DIRS, DataPaths
from experiments.data.teacher import LDATeacher
from experiments.factorization.generate import NEW_TOKENS, TOP_K


def cut(texts: Sequence[str], *, tokenizer: Any, length: int = NEW_TOKENS) -> list[str]:
    """The first ``length`` tokens of each text."""

    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return tokenizer.batch_decode([row[:length] for row in ids], skip_special_tokens=True)


def ceiling(*, theta: np.ndarray, topics: np.ndarray) -> dict[str, Any]:
    """Top-1 and Top-k with every topic weighing the same, from the judge's mixtures and each post's own topic."""

    top1 = theta.argmax(1) == topics
    topk = (np.argsort(-theta, 1)[:, :TOP_K] == topics[:, None]).any(1)
    present = sorted(set(topics.tolist()))
    return {
        "top1": float(np.mean([top1[topics == k].mean() for k in present])),
        f"top{TOP_K}": float(np.mean([topk[topics == k].mean() for k in present])),
        "posts": int(len(topics)),
        "topics": len(present),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The LDA judge on the real test posts, cut to the written length.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/generation")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B", help="whose tokens set the length")
    args = parse_args_with_config(parser, argv)
    output_dir = Path(args.output_dir)
    refuse_protected_path(output_dir, protected_dirs=PROTECTED_DIRS)

    from transformers import AutoTokenizer

    paths = DataPaths(data_dir=args.data_dir)
    corpus = load_corpus(paths=paths)
    teacher = LDATeacher(paths=paths)
    topics = np.asarray(teacher.theta(corpus.test_texts)).argmax(1)  # the posts generate averages for each topic
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    theta = np.asarray(teacher.theta(cut(corpus.test_texts, tokenizer=tokenizer)))
    result = {"length_tokens": NEW_TOKENS, **ceiling(theta=theta, topics=topics)}
    print(f"{result['posts']:,} English test posts cut to {NEW_TOKENS} tokens: Top-1 {result['top1']:.3f}, Top-{TOP_K} {result[f'top{TOP_K}']:.3f}")
    write_json(output_dir / "judge_ceiling.json", result, indent=1)
    print(f"wrote {output_dir / 'judge_ceiling.json'}")


if __name__ == "__main__":
    main()
