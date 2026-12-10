"""Experiment 2 without a model: the data builder, the targets, the alignment average, the paper's regions, and the configs."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import pytest
import torch

from conftest import REPO_ROOT
from experiments.composition.config import (
    load_run_config,
    parse_composition_evaluation_config,
    parse_composition_train_config,
)
from experiments.composition import build_data
from experiments.composition.data import Supervision, load_judges, read_split
from experiments.composition.evaluate import cell_name, region_scores
from experiments.composition.model import alignment_over_slice

PAPER = REPO_ROOT / "configs" / "paper"
GENRES = ("Toys_and_Games", "Books", "Electronics")
SENTIMENTS = ("low", "medium", "high")
SUPERVISION = Supervision(genres=GENRES, sentiments=SENTIMENTS)


def test_targets_follow_the_two_slices() -> None:
    items = [
        {"genre": "Toys_and_Games", "sentiment": "high"},  # both targets
        {"genre": "Books", "sentiment": "high"},  # genre target only
        {"genre": "Toys_and_Games", "sentiment": "low"},  # sentiment target only
        {"genre": "Books", "sentiment": "medium"},  # none
    ]
    target = SUPERVISION.targets(items)
    genre, sentiment = target[:, :3], target[:, 3:]
    assert genre.sum(1).tolist() == [1, 1, 0, 0] and sentiment.sum(1).tolist() == [1, 0, 1, 0]
    assert genre[1, 1] == 1 and sentiment[2, 0] == 1
    assert [SUPERVISION.has_target(item) for item in items] == [True, True, True, False]


def test_label_smoothing_spreads_over_the_other_classes() -> None:
    smoothed = Supervision(genres=GENRES, sentiments=SENTIMENTS, label_smoothing=0.2).targets([{"genre": "Books", "sentiment": "high"}])
    assert torch.allclose(smoothed[0, :3], torch.tensor([0.1, 0.8, 0.1]))
    assert smoothed[0, 3:].sum() == 0


def test_alignment_is_averaged_over_its_own_slice() -> None:
    target = SUPERVISION.targets([{"genre": g, "sentiment": "high" if i < 2 else "low"} for i, g in enumerate(GENRES * 2)])[:, :3]
    mu = torch.randn(len(target), 3, requires_grad=True)
    per_row = -(target * torch.log_softmax(mu, -1)).sum(-1)
    assert torch.allclose(alignment_over_slice(target=target, mu=mu, align_mean="slice"), per_row[:2].mean())
    assert torch.allclose(alignment_over_slice(target=target, mu=mu, align_mean="batch"), per_row.mean())
    empty = alignment_over_slice(target=torch.zeros(2, 3), mu=mu[:2], align_mean="slice")
    assert empty.item() == 0 and empty.requires_grad


def test_regions_are_the_papers() -> None:
    # genre right only on the Toys row, sentiment right only on the high column, both right only where they meet
    grid = {
        cell_name(g, s): {
            "genre_right": float(g == "Toys_and_Games"),
            "sentiment_right": float(s == "high"),
            "both_right": float(g == "Toys_and_Games" and s == "high"),
        }
        for g in GENRES
        for s in SENTIMENTS
    }
    regions = region_scores(grid=grid, supervision=SUPERVISION)
    assert regions["overlap"] == {"genre": 1.0, "sentiment": 1.0, "joint": 0.2}  # the union holds 5 cells
    assert regions["outside"] == {"genre": 0.0, "sentiment": 0.0, "joint": 0.0}
    assert regions["all"] == {"joint": round(1 / 9, 4)}


@pytest.mark.parametrize("mu_from", ["h", "delta"])
def test_paper_configs_parse_and_round_trip(mu_from: str, tmp_path: Path) -> None:
    config, settings, values = parse_composition_train_config(["--config", str(PAPER / f"composition_{mu_from}.json")])
    assert config.recipe.model.mu_from == mu_from and config.recipe.model.num_topics == 11
    assert (settings.genre_target_on, settings.sentiment_target_on, settings.align_mean) == ("high", "Toys_and_Games", "slice")
    (tmp_path / "config.json").write_text(json.dumps(values))
    saved = load_run_config(tmp_path)
    assert saved.recipe == config.recipe and saved.settings == settings
    evaluation = parse_composition_evaluation_config(["--config", str(PAPER / f"composition_evaluation_{mu_from}.json")])
    assert not evaluation.is_partial


def test_bad_settings_raise() -> None:
    with pytest.raises(ValueError, match="label_smoothing"):
        parse_composition_train_config(["--config", str(PAPER / "composition_h.json"), "--label-smoothing", "1.5"])
    with pytest.raises(ValueError, match="genre_target_on"):
        Supervision(genres=GENRES, sentiments=SENTIMENTS, genre_target_on="Books")
    with pytest.raises(ValueError, match="read-only"):
        parse_composition_evaluation_config(["--run-dir", "x", "--output-dir", str(REPO_ROOT / "models" / "x")])


def test_build_data_writes_what_training_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(0)
    stars = {"low": (1.0, 2.0), "medium": (3.0,), "high": (5.0,)}
    feeling = {"low": "awful broken refund", "medium": "okay average mixed", "high": "great love perfect"}
    raw = tmp_path / "raw"
    raw.mkdir()
    for g, genre in enumerate(build_data.GENRES):
        lines = []
        for sentiment, ratings in stars.items():
            for k in range(120):
                words = [f"genre{g}x{rng.randrange(6)}" for _ in range(20)] + feeling[sentiment].split() * 4 + [f"review{g}x{sentiment}x{k}"]
                rng.shuffle(words)
                lines.append({"rating": rng.choice(ratings), "title": "", "text": " ".join(words)})
        lines += [{"rating": 4.0, "text": "fine " * 40}, {"rating": 5.0, "text": "short " * 10}, lines[0]]  # dropped: 4 stars, too short, a duplicate
        (raw / f"{genre}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setattr(build_data, "JUDGE_PER_CELL", 30)
    monkeypatch.setattr(build_data, "SIZES", ({"train": 6, "val": 2, "test": 2},))
    build_data.build(raw_dir=raw, output_dir=tmp_path / "amazon")

    splits = {name: read_split(tmp_path / "amazon", name) for name in ("train", "val", "test")}
    for name, per_cell in (("train", 6), ("val", 2), ("test", 2)):
        cells = Counter((item["genre"], item["sentiment"]) for item in splits[name])
        assert len(cells) == 33 and set(cells.values()) == {per_cell}
    items = [item for split in splits.values() for item in split]
    assert len({item["text"] for item in items}) == len(items) and all(item["rating"] != 4.0 for item in items)
    judges = load_judges(tmp_path / "amazon")
    assert judges.genres == build_data.GENRES and judges.sentiments == build_data.BINS
