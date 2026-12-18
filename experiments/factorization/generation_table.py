"""Table 1 from the generation runs of several seeds: shares of the texts per language, mean and std across seeds.

    python -m experiments.factorization.generation_table outputs/generation/seed_{1,2,3,4,5}

English is the latent alone; German, French, Spanish and Chinese are written after their cue. The std is the sample
std (n - 1). Values are rounded half up from their exact fractions, as printed in the paper.
"""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import statistics
from typing import Any, Sequence

from core.runs.io import read_json, refuse_protected_path, write_json
from experiments.data.paths import PROTECTED_DIRS

MODELS = ("h", "delta")
LABELS = {"h": "h", "delta": "Δh"}
ROWS = (("English", "none"), ("German", "de"), ("French", "fr"), ("Spanish", "es"), ("Chinese", "zh"))
COLUMNS = (("Top-1", "top1", 2), ("Top-3", "top3", 2), ("In language", "in_language", 3))  # name, key, decimals


def exact_sqrt(value: Fraction) -> Decimal:
    """The square root to 40 digits; exact when the root is a short decimal."""

    with localcontext() as context:
        context.prec = 40
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def rounded(value: Fraction | Decimal, places: int) -> str:
    """Half up, from the exact value."""

    if isinstance(value, Fraction):
        with localcontext() as context:
            context.prec = 40
            value = Decimal(value.numerator) / Decimal(value.denominator)
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def cell(shares: Sequence[Fraction], places: int, with_std: bool) -> dict[str, Any]:
    """Mean and sample std of one cell, as numbers and as printed."""

    mean = sum(shares, Fraction(0)) / len(shares)
    std = exact_sqrt(statistics.variance(shares)) if len(shares) > 1 else None
    printed = rounded(mean, places)
    if with_std and std is not None:
        printed += f" ± {rounded(std, places)}"
    return {"mean": float(mean), "std": None if std is None else float(std), "printed": printed}


def build_table(runs: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """``table[language][column][model]``."""

    table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for language, cue in ROWS:
        table[language] = {}
        for column, key, places in COLUMNS:
            table[language][column] = {}
            for model in MODELS:
                shares = [Fraction(run["models"][model][cue][key], run["models"][model][cue]["out_of"]) for run in runs]
                table[language][column][model] = cell(shares, places, with_std=key != "in_language")
    return table


def load_runs(folders: Sequence[Path]) -> list[dict[str, Any]]:
    """The ``results.json`` of each folder, one seed each."""

    runs = [read_json(Path(folder) / "results.json") for folder in folders]
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Each run should have its own seed, got {seeds}.")
    if any(run["partial"] for run in runs):
        print("warning: some runs used small-data settings, so the numbers cannot match the paper's")
    return runs


def print_table(table: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> None:
    header = "".join(f"{f'{column} {LABELS[model]}':>16s}" for column, _, _ in COLUMNS for model in MODELS)
    print(f"{'':10s}{header}")
    for language, columns in table.items():
        print(f"{language:10s}" + "".join(f"{columns[column][model]['printed']:>16s}" for column, _, _ in COLUMNS for model in MODELS))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Table 1 from generation runs, one folder per seed.")
    parser.add_argument("runs", nargs="+", type=Path, help="output folders of experiments.factorization.generate")
    parser.add_argument("--output", type=Path, default=None, help="also write the table to this JSON file")
    args = parser.parse_args(argv)
    if args.output is not None:
        refuse_protected_path(args.output, protected_dirs=PROTECTED_DIRS)
    runs = load_runs(args.runs)
    table = build_table(runs)
    print(f"seeds {[run['seed'] for run in runs]}; shares of {runs[0]['models']['h']['none']['out_of']} texts per language")
    print_table(table)
    if args.output is not None:
        write_json(args.output, {"seeds": [run["seed"] for run in runs], "table": table}, indent=1)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
