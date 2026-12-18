"""The generation's language reader, sentence splitter, config, ceiling and table, with no language model."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from core.runs.io import write_json
from experiments.factorization.config import GenerationConfig, parse_generation_config
from experiments.factorization.generate import CUES, LANGUAGE_OF, detect_language, sentences
from experiments.factorization.generation_table import ROWS, build_table, cell, load_runs, rounded
from experiments.factorization.judge_ceiling import ceiling

PAPER = REPO_ROOT / "configs" / "paper"


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("The cost of the system is not what it was for the people who have it.", "en"),
        ("Der Text handelt von der Regierung und ist nicht für die Presse.", "de"),
        ("Le texte parle de la loi et les gens qui sont dans la rue avec moi.", "fr"),
        ("El texto trata sobre los gastos del gobierno y las leyes para el pueblo.", "es"),
        ("这篇文章是关于美国政府的预算问题。", "zh"),
        ("1234 5678 +++ ///", "other"),
    ],
)
def test_detect_language(text: str, lang: str) -> None:
    assert detect_language(text) == lang


def test_sentences_cut_long_ones() -> None:
    assert sentences("One two. Three four! Five?") == ["One two.", "Three four!", "Five?"]
    long = " ".join(f"w{i}" for i in range(130))
    assert [len(piece.split()) for piece in sentences(long)] == [60, 60, 10]
    chinese = "汉" * 500
    assert [len(piece) for piece in sentences(chinese)] == [240, 240, 20]


def test_every_cue_asks_for_a_language() -> None:
    assert set(CUES) == set(LANGUAGE_OF)
    assert {cue for _, cue in ROWS} <= set(CUES) and CUES["none"] is None


def test_generation_config(tmp_path: Path) -> None:
    config = parse_generation_config(["--config", str(PAPER / "generation.json")])
    assert (config.seed, config.per_topic, config.is_partial) == (1, 10, False)
    assert config.runs_dir == Path("models/seeds/seed_1")
    assert parse_generation_config(["--config", str(PAPER / "generation.json"), "--max-test-texts", "300"]).is_partial
    with pytest.raises(ValueError, match="per_topic"):
        GenerationConfig(runs_dir=tmp_path, data_dir=tmp_path, output_dir=tmp_path / "out", per_topic=0)
    with pytest.raises(ValueError, match="read-only"):
        GenerationConfig(runs_dir=tmp_path, data_dir=tmp_path, output_dir=REPO_ROOT / "models" / "x")


def test_ceiling_weighs_topics_the_same() -> None:
    topics = np.array([0, 0, 0, 1])
    theta = np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.2, 0.8]])  # topic 0: 2 of 3 right; topic 1: 1 of 1
    result = ceiling(theta=theta, topics=topics)
    assert result["top1"] == pytest.approx((2 / 3 + 1) / 2) and result["top3"] == 1.0 and result["topics"] == 2


def test_rounding_is_half_up_on_exact_values() -> None:
    # 0.435 and 0.035 are below their float values' halves, so float rounding would print 0.43 and 0.03 or 0.04
    shares = [Fraction(80, 200), Fraction(87, 200), Fraction(94, 200)]
    assert cell(shares, 2, with_std=True)["printed"] == "0.44 ± 0.04"
    assert rounded(Fraction(598, 600), 3) == "0.997"


def _run(tmp_path: Path, seed: int, counts: dict[str, tuple[int, int, int]]) -> Path:
    models = {
        model: {cue: {"top1": top1, "top3": top3, "in_language": in_language, "out_of": 200} for cue, (top1, top3, in_language) in counts.items()}
        for model in ("h", "delta")
    }
    folder = tmp_path / f"seed_{seed}"
    write_json(folder / "results.json", {"seed": seed, "partial": False, "models": models})
    return folder


def test_table_from_runs(tmp_path: Path) -> None:
    cues = [cue for _, cue in ROWS]
    folders = [_run(tmp_path, seed, {cue: (60 + seed, 100 + seed, 199) for cue in cues}) for seed in (1, 2, 3)]
    table = build_table(load_runs(folders))
    assert table["English"]["Top-1"]["h"]["printed"] == "0.31 ± 0.01"
    assert table["Chinese"]["In language"]["delta"]["printed"] == "0.995"
    with pytest.raises(ValueError, match="own seed"):
        load_runs([folders[0], folders[0]])
