"""The trajectory analysis on planted states: scores and maps, with no language model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from core.analysis.representation import TextIndex
from core.analysis.trajectory import checkpoint_row, nearest_saved_steps, pca_map
from core.runs.io import read_json
from experiments.factorization.config import TrajectoryConfig, parse_trajectory_config
from experiments.factorization.trajectory import run_trajectory
from experiments.factorization.trajectory_cache import MODELS, TrajectoryPaths, write_json_whole, write_npz
from experiments.factorization.trajectory_results import build_maps

LANGS = ["en", "de", "fr", "es", "zh"]
NUM_DOCS, HIDDEN, TOPICS = 12, 6, 4


def test_step_zero_of_the_delta_model_gives_none_not_noise() -> None:
    index = TextIndex(num_langs=5, num_docs=NUM_DOCS)
    rng = np.random.default_rng(0)
    target = rng.dirichlet(np.ones(TOPICS), size=NUM_DOCS)
    mu = np.tile(np.array([0.1, 0.5, -0.2, 0.0], dtype=np.float32), (60, 1))
    row = checkpoint_row(mu=mu, target=target, index=index, langs=LANGS)
    assert row["language_probe"] is None
    assert row["topic"]["en"] == int((target.argmax(1) == 1).sum())  # one point: everyone gets its top topic


def test_nearest_saved_steps_uses_saved_steps_only() -> None:
    saved = [0, 10, 20, 30, 40, 50, 100, 825]
    assert nearest_saved_steps(wanted=[0, 10, 25, 50, 800, 2200], saved=saved) == [0, 10, 20, 50, 825]


def test_pca_map_is_the_centered_projection_with_fixed_signs() -> None:
    rng = np.random.default_rng(0)
    mu = (rng.normal(size=(200, 4)) * [5.0, 2.0, 0.5, 0.1] + [1.0, -2.0, 0.0, 3.0]).astype(np.float32)
    xy = pca_map(mu)
    assert xy.shape == (200, 2) and np.allclose(xy.mean(0), 0, atol=1e-9)
    assert xy[:, 0].var() > xy[:, 1].var() > 0.5 * 2.0**2  # the two widest directions, widest first
    assert np.allclose(pca_map(-mu)[:, 0], -xy[:, 0])  # the sign follows the data, not the run
    assert np.allclose(pca_map(mu), xy)


def test_trajectory_configs_parse(tmp_path: Path) -> None:
    config = parse_trajectory_config(["--config", str(REPO_ROOT / "configs" / "paper" / "trajectory.json"), "--from-cache"])
    assert config.from_cache and not config.is_partial and 2200 in config.map_steps
    assert config.output_dir == Path("outputs/checkpointed")
    with pytest.raises(ValueError, match="read-only"):
        TrajectoryConfig(runs_dir=tmp_path, data_dir=tmp_path, output_dir=REPO_ROOT / "models")


def _plant_cache(paths: TrajectoryPaths) -> None:
    """What ``trajectory_encode.py`` leaves behind, made of planted numbers."""

    rng = np.random.default_rng(0)
    target = rng.dirichlet(np.ones(TOPICS), size=NUM_DOCS)
    write_npz(
        paths.labels_npz,
        text_lang=np.repeat(np.arange(5), NUM_DOCS),
        text_doc=np.tile(np.arange(NUM_DOCS), 5),
        topic=np.tile(target.argmax(1), 5),
        target=target,
    )
    write_json_whole(
        paths.labels_json,
        {
            "langs": LANGS,
            "lang_names": ["English", "German", "French", "Spanish", "Chinese"],
            "num_docs": NUM_DOCS,
            "topic_names": [f"{k}: word word" for k in range(TOPICS)],
            "encoder_max_tokens": 512,
        },
    )
    steps = [0, 2, 4]
    off = rng.normal(size=(60, HIDDEN)).astype(np.float32)
    head = rng.normal(size=(HIDDEN, TOPICS)).astype(np.float32)
    for model in MODELS:
        write_json_whole(paths.run_json(model), {"steps": steps, "final_step": 4, "kept_step": 2, "kept_epoch": 1})
        for step in steps:
            delta = (step / 4 * rng.normal(size=off.shape)).astype(np.float32)
            read = off + delta if model == "h" else delta
            write_npz(paths.states(model, step), mu=read @ head)


def test_results_and_maps_come_from_the_cache_alone(tmp_path: Path) -> None:
    config = TrajectoryConfig(runs_dir=tmp_path / "none", data_dir=tmp_path / "none", output_dir=tmp_path, map_steps=(0, 2, 4), from_cache=True)
    paths = TrajectoryPaths(output_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="from-cache"):
        run_trajectory(config=config)
    _plant_cache(paths)
    run_trajectory(config=config)

    results = read_json(paths.results)
    assert results["map"] == {"projection": "pca", "components": 2} and results["majority"] > 0
    delta = results["models"]["delta"]
    assert set(delta["rows"]) == {"0", "2", "4"}
    assert delta["rows"]["0"]["language_probe"] is None
    assert delta["rows"]["4"]["language_probe"] is not None

    with np.load(paths.maps("delta")) as maps:
        assert np.isnan(maps["pca"][0]).all() and np.isfinite(maps["pca"][1]).all()
    with np.load(paths.maps("h")) as maps:
        assert np.isfinite(maps["pca"]).all()

    # A map is tied to the checkpoints behind it: new md5s rebuild it, and the same ones reuse it.
    before = paths.maps("h").stat().st_mtime_ns
    build_maps(config=config, paths=paths)
    assert paths.maps("h").stat().st_mtime_ns == before
    run = read_json(paths.run_json("h"))
    write_json_whole(paths.run_json("h"), {**run, "checkpoint_md5": {"0": "a", "2": "b", "4": "c"}})
    build_maps(config=config, paths=paths)
    assert paths.maps("h").stat().st_mtime_ns != before
