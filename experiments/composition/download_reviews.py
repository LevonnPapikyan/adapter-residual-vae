"""Download a spread-out sample of Amazon Reviews 2023 categories (McAuley Lab, on Hugging Face). Standard library and curl.

    python -m experiments.composition.download_reviews --output-dir outputs/amazon/raw

For each category file ``raw/review_categories/<Category>.jsonl``, ``slices`` slices of 15 MB are read with HTTP range
requests at evenly spaced offsets, so the reviews come from across the whole file and not from a few products. Only
whole lines are kept. Each review keeps ``rating``, ``title``, ``text``, ``parent_asin`` and ``timestamp``; everything
else (user ids, images) is dropped. Writes ``<output_dir>/<Category>.jsonl``.

The paper's data used 40 slices of each of the 11 categories of ``build_data.GENRES``: about 600 MB per category.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import urllib.request

from core.runs.io import refuse_protected_path
from experiments.composition.build_data import GENRES
from experiments.data.paths import PROTECTED_DIRS

API = "https://huggingface.co/api/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/review_categories"
BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/"
SLICE = 15_000_000
FIELDS = ("rating", "title", "text", "parent_asin", "timestamp")


def download(*, output_dir: Path, slices: int, categories: list[str]) -> None:
    """Write ``<output_dir>/<Category>.jsonl`` for every category not downloaded yet."""

    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = {Path(item["path"]).stem: item["size"] for item in json.load(urllib.request.urlopen(API)) if item.get("type") == "file"}
    for category in categories:
        out = output_dir / f"{category}.jsonl"
        if out.exists():
            print(f"{category}: already downloaded", flush=True)
            continue
        size, kept, unreadable = sizes[category], 0, 0
        part = out.with_suffix(".part")
        with open(part, "w", encoding="utf-8") as f:
            for k in range(slices):
                start = k * (size - SLICE) // (slices - 1)
                raw = subprocess.run(
                    ["curl", "-s", "-L", "--fail", "--retry", "3", "-r", f"{start}-{start + SLICE - 1}", BASE + category + ".jsonl"],
                    check=True,
                    capture_output=True,
                ).stdout
                lines = raw.split(b"\n")
                lines = (lines if start == 0 else lines[1:])[:-1]  # drop the cut first line (unless at the file start) and the cut last line
                for line in lines:
                    try:
                        review = json.loads(line)
                    except ValueError:
                        unreadable += 1
                        continue
                    f.write(json.dumps({key: review.get(key) for key in FIELDS}, ensure_ascii=False) + "\n")
                    kept += 1
                print(f"{category}: slice {k + 1}/{slices}, {kept} reviews", flush=True)
        part.rename(out)
        print(f"{category}: {kept} reviews kept, {unreadable} unreadable lines, file size {size / 1e9:.2f} GB", flush=True)
    print("done", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default="outputs/amazon/raw")
    parser.add_argument("--slices", type=int, default=40)
    parser.add_argument("--categories", nargs="+", default=list(GENRES))
    args = parser.parse_args(argv)
    output_dir = refuse_protected_path(args.output_dir, protected_dirs=PROTECTED_DIRS)
    download(output_dir=output_dir, slices=args.slices, categories=args.categories)


if __name__ == "__main__":
    main()
