"""Build the data of Experiment 2 from the downloaded reviews: clean them, train the two judges, filter and balance.

    python -m experiments.composition.build_data --raw-dir outputs/amazon/raw --output-dir outputs/amazon

Genres: the 11 categories of ``GENRES``. Sports_and_Outdoors was considered and left out: it overlaps Clothing,
Automotive and Toys, the genre judge got it right only 60% of the time, and too few of its low and medium reviews
passed the filter. Sentiment: low (1 to 2 stars), medium (3), high (5 only); 4-star reviews are dropped so the bins
are further apart.

1. Text: the review's title and body (HTML tags removed), kept if 30 to 200 words, cut to 150 words; duplicates are
   removed within a category. Each category is reduced to a random sample of its (genre, sentiment) cells as it is
   read, so memory stays bounded.
2. Judges, trained on a judge pool of up to 6,000 reviews per cell that never enters the VAE data: one TF-IDF
   vectorizer (words and word pairs, sublinear tf) and two multinomial logistic regressions, genre and sentiment.
   10% of the pool is held out to report their accuracy.
3. Filter: a review is kept if both judges give its true label a probability of at least 0.9.
4. Balance: 1,000 training, 150 validation and 150 test reviews per cell if every cell kept at least 1,300 reviews;
   otherwise 500, 150 and 150 if every cell kept at least 800 (the paper's data); otherwise the medium bin is dropped
   and steps 2 to 4 run again with two bins.

All random draws come from one generator seeded 0, in a fixed order, so the same raw files give the same data.
Writes ``train.json``, ``val.json``, ``test.json`` (lists of ``{text, genre, rating, parent_asin, sentiment}``),
``judges.joblib`` and ``report.json`` into ``output_dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from core.runs.io import refuse_protected_path
from experiments.data.paths import PROTECTED_DIRS

GENRES = (
    "Toys_and_Games",
    "Books",
    "Electronics",
    "Beauty_and_Personal_Care",
    "Grocery_and_Gourmet_Food",
    "Pet_Supplies",
    "Video_Games",
    "Movies_and_TV",
    "Automotive",
    "Clothing_Shoes_and_Jewelry",
    "Musical_Instruments",
)
BINS = ("low", "medium", "high")
JUDGE_PER_CELL = 6000
CANDIDATES_PER_CELL = 40000
THRESHOLD = 0.9
SIZES = ({"train": 1000, "val": 150, "test": 150}, {"train": 500, "val": 150, "test": 150})
TAG = re.compile(r"<[^>]+>")


def sentiment_of(rating: float, bins: list[str]) -> str | None:
    """The sentiment bin of a star rating; None for 4 stars, and for 3 stars without a medium bin."""

    if rating <= 2:
        return "low"
    if rating == 5:
        return "high"
    if rating == 3 and "medium" in bins:
        return "medium"
    return None


def clean(review: dict) -> str | None:
    """Title and body as one text of at most 150 words; None outside 30 to 200 words."""

    title = " ".join(TAG.sub(" ", review.get("title") or "").split())
    body = " ".join(TAG.sub(" ", review.get("text") or "").split())
    text = f"{title}. {body}" if title and title[-1] not in ".!?" else f"{title} {body}".strip()
    words = text.split()
    if not 30 <= len(words) <= 200:
        return None
    return " ".join(words[:150])


def read_categories(*, raw_dir: Path, rng: np.random.Generator) -> tuple[dict, dict]:
    """Per (genre, sentiment) cell, a random sample large enough for every later step; and the counts for the report."""

    cell_pool: dict = {}
    report: dict = {"raw": {}, "clean": {}}
    for genre in GENRES:
        per_bin: dict = {b: [] for b in BINS}
        seen: set[str] = set()
        n_raw = 0
        with open(raw_dir / f"{genre}.jsonl", encoding="utf-8") as f:
            for line in f:
                n_raw += 1
                review = json.loads(line)
                if review.get("rating") is None:
                    continue
                b = sentiment_of(float(review["rating"]), list(BINS))
                if b is None:
                    continue
                text = clean(review)
                if text is None or text.lower() in seen:
                    continue
                seen.add(text.lower())
                per_bin[b].append({"text": text, "genre": genre, "rating": float(review["rating"]), "parent_asin": review.get("parent_asin")})
        report["raw"][genre] = n_raw
        report["clean"][genre] = {b: len(v) for b, v in per_bin.items()}
        for b, items in per_bin.items():
            order = rng.permutation(len(items))[: JUDGE_PER_CELL + CANDIDATES_PER_CELL]
            cell_pool[(genre, b)] = [items[i] | {"sentiment": b} for i in order]
        print(f"{genre}: {n_raw} read, kept after cleaning {report['clean'][genre]}", flush=True)
        del per_bin, seen
    return cell_pool, report


def run(*, cell_pool: dict, bins: list[str], rng: np.random.Generator) -> dict:
    """Train the judges, filter, and split; ``too_small`` lists the cells that kept too few reviews."""

    cells = [(g, s) for g in GENRES for s in bins]
    available = {f"{g} | {s}": len(cell_pool[(g, s)]) for g, s in cells}
    judge_pool, candidates = [], []
    for cell in cells:
        items = cell_pool[cell]
        n_judge = min(JUDGE_PER_CELL, len(items) // 3)
        judge_pool += items[:n_judge]
        candidates += items[n_judge:]
    perm = rng.permutation(len(judge_pool))
    judge_pool = [judge_pool[i] for i in perm]
    n_hold = len(judge_pool) // 10
    held, fit = judge_pool[:n_hold], judge_pool[n_hold:]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=400_000, sublinear_tf=True, strip_accents="unicode")
    x_fit = vectorizer.fit_transform([r["text"] for r in fit])
    x_held = vectorizer.transform([r["text"] for r in held])
    judges, accuracy = {}, {}
    for factor, classes in (("genre", list(GENRES)), ("sentiment", bins)):
        y_fit = np.array([classes.index(r[factor]) for r in fit])
        y_held = np.array([classes.index(r[factor]) for r in held])
        model = LogisticRegression(max_iter=3000, C=4.0)
        model.fit(x_fit, y_fit)
        predicted = model.predict(x_held)
        judges[factor] = model
        accuracy[factor] = {
            "held_out_accuracy": round(float((predicted == y_held).mean()), 3),
            "per_class": {c: round(float((predicted[y_held == i] == i).mean()), 3) for i, c in enumerate(classes)},
            "confusion": confusion_matrix(y_held, predicted).tolist(),
            "classes": classes,
        }
        print(f"{factor} judge: held-out accuracy {accuracy[factor]['held_out_accuracy']}, per class {accuracy[factor]['per_class']}", flush=True)

    kept: dict = {cell: [] for cell in cells}
    for start in range(0, len(candidates), 200_000):  # in chunks, to keep the TF-IDF matrix small
        chunk = candidates[start : start + 200_000]
        x = vectorizer.transform([r["text"] for r in chunk])
        p_genre, p_sent = judges["genre"].predict_proba(x), judges["sentiment"].predict_proba(x)
        for i, r in enumerate(chunk):
            if p_genre[i, GENRES.index(r["genre"])] >= THRESHOLD and p_sent[i, bins.index(r["sentiment"])] >= THRESHOLD:
                kept[(r["genre"], r["sentiment"])].append(r)
    survived = {f"{g} | {s}": len(v) for (g, s), v in kept.items()}
    print("kept after the 0.9 filter:", json.dumps(survived), flush=True)
    result = {"bins": bins, "available": available, "kept_after_filter": survived, "judges": accuracy, "judge_pool": {"fit": len(fit), "held_out": len(held)}}
    smallest = min(survived.values())
    sizes = next((s for s in SIZES if smallest >= sum(s.values())), None)
    if sizes is None:
        result["too_small"] = [k for k, v in survived.items() if v < sum(SIZES[-1].values())]
        return result
    splits: dict = {name: [] for name in sizes}
    for cell in cells:
        start = 0
        for name, n in sizes.items():
            splits[name] += kept[cell][start : start + n]
            start += n
    for name in splits:
        perm = rng.permutation(len(splits[name]))
        splits[name] = [splits[name][i] for i in perm]
    result["per_cell"] = sizes
    result["splits"] = {name: len(v) for name, v in splits.items()}
    result["_data"] = (splits, vectorizer, judges)
    return result


def build(*, raw_dir: Path, output_dir: Path) -> None:
    """Steps 1 to 4 of the module docstring; writes the five files."""

    rng = np.random.default_rng(0)
    cell_pool, report = read_categories(raw_dir=raw_dir, rng=rng)
    result = run(cell_pool=cell_pool, bins=list(BINS), rng=rng)
    report["three_bins"] = {k: v for k, v in result.items() if k != "_data"}
    if "too_small" in result:
        print(f"three bins: cells too small: {result['too_small']}; falling back to two bins (low, high)", flush=True)
        result = run(cell_pool=cell_pool, bins=["low", "high"], rng=rng)
        report["two_bins"] = {k: v for k, v in result.items() if k != "_data"}
    output_dir.mkdir(parents=True, exist_ok=True)
    if "too_small" in result:
        report["status"] = "too few reviews even with two bins"
        (output_dir / "report.json").write_text(json.dumps(report, indent=1))
        raise SystemExit(f"cells too small: {result['too_small']}")
    splits, vectorizer, judges = result["_data"]
    for name, items in splits.items():
        (output_dir / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False))
    joblib.dump(
        {"vectorizer": vectorizer, "genre": judges["genre"], "sentiment": judges["sentiment"], "genres": list(GENRES), "sentiments": result["bins"], "threshold": THRESHOLD},
        output_dir / "judges.joblib",
    )
    report["status"] = f"done with {len(result['bins'])} sentiment bins, {result['per_cell']} per cell"
    (output_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(report["status"], json.dumps(result["splits"]), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default="outputs/amazon/raw")
    parser.add_argument("--output-dir", default="outputs/amazon")
    args = parser.parse_args(argv)
    output_dir = refuse_protected_path(args.output_dir, protected_dirs=PROTECTED_DIRS)
    build(raw_dir=Path(args.raw_dir), output_dir=output_dir)


if __name__ == "__main__":
    main()
