"""Tests for :mod:`psv.config` (SPEC §9.6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from psv.config import (
    build_run_record,
    canonical_json,
    config_hash,
    git_commit,
    git_is_dirty,
    git_state,
    load_config,
    require_clean,
    runtime_versions,
)

CONFIG = {
    "run": {"arm": "B0", "seed": 0, "geometry": "Giso"},
    "model": {"name": "dinov2-base", "image_size": 224},
    "data": {"dataset": "waterbirds", "num_classes": 2},
}


def test_hash_stable_across_key_order() -> None:
    reordered = {
        "data": {"num_classes": 2, "dataset": "waterbirds"},
        "model": {"image_size": 224, "name": "dinov2-base"},
        "run": {"geometry": "Giso", "seed": 0, "arm": "B0"},
    }
    assert config_hash(CONFIG) == config_hash(reordered)
    assert canonical_json(CONFIG) == canonical_json(reordered)


def test_hash_changes_when_any_value_changes() -> None:
    baseline = config_hash(CONFIG)
    changes = [
        ("run", "seed", 1),
        ("run", "arm", "B1"),
        ("model", "image_size", 256),
        ("data", "dataset", "fmow"),
    ]
    for section, key, value in changes:
        mutated = json.loads(json.dumps(CONFIG))
        mutated[section][key] = value
        assert config_hash(mutated) != baseline, (section, key, value)
    # a float/int distinction is a value change in canonical JSON
    assert config_hash({"x": 1}) != config_hash({"x": 1.0})
    # list order is part of the value
    assert config_hash({"x": [1, 2]}) != config_hash({"x": [2, 1]})


def test_hash_format_and_canonical_json() -> None:
    digest = config_hash(CONFIG)
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")
    text = canonical_json(CONFIG)
    assert " " not in text and "\n" not in text
    assert json.loads(text) == CONFIG


def test_canonical_json_rejects_non_finite_and_non_mapping() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"x": float("inf")})
    with pytest.raises(TypeError):
        canonical_json([("x", 1)])  # type: ignore[arg-type]


def test_canonical_json_handles_paths() -> None:
    assert canonical_json({"out": Path("a/b")}) == '{"out":"a/b"}'


def test_load_config_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(CONFIG, sort_keys=False), encoding="utf-8")
    loaded = load_config(path)
    assert loaded == CONFIG
    assert config_hash(loaded) == config_hash(CONFIG)


def test_load_config_requires_mapping(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(path)


def test_git_state_on_non_repo_and_clean_guard(tmp_path: Path) -> None:
    assert git_commit(tmp_path) is None
    assert git_is_dirty(tmp_path) is True
    assert git_state(tmp_path) == (None, True)
    with pytest.raises(RuntimeError):
        require_clean(repo_dir=tmp_path)
    assert require_clean(allow_dirty=True, repo_dir=tmp_path) == (None, True)


def test_build_run_record_contains_provenance() -> None:
    record = build_run_record(CONFIG, allow_dirty=True, include_gpu=False)
    assert record["config"] == CONFIG
    assert record["config_hash"] == config_hash(CONFIG)
    assert record["git_commit"] is None or isinstance(record["git_commit"], str)
    assert isinstance(record["git_dirty"], bool)
    versions = record["versions"]
    for key in ("python", "platform", "libraries", "cuda", "cudnn", "gpu", "driver"):
        assert key in versions
    assert versions["gpu"] is None  # include_gpu=False
    assert isinstance(versions["libraries"], dict)


def test_build_run_record_refuses_dirty_tree(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        build_run_record(CONFIG, repo_dir=tmp_path, allow_dirty=False, include_gpu=False)


def test_runtime_versions_without_gpu() -> None:
    versions = runtime_versions(include_gpu=False)
    assert versions["python"]
    assert versions["libraries"]["numpy"] is not None
    assert versions["gpu"] is None
