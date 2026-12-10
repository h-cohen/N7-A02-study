"""CPU-only tests for the P0 precision gate fallback path (no GPU, no forwards).

The gate script is imported by path because ``scripts/`` is not on the pytest
``pythonpath``.  Its module-level GPU bootstrap is satisfied by pinning
``CUDA_VISIBLE_DEVICES`` for the duration of the import only; nothing here ever
touches CUDA.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from psv.calibrate import CalibrationError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "p0_precision.py"


@pytest.fixture(scope="module")
def precision_mod():
    spec = importlib.util.spec_from_file_location(
        "p0_precision_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
        spec.loader.exec_module(module)
    return module


class _FakePerturber:
    def __init__(self) -> None:
        self.restored = 0

    def restore(self) -> None:
        self.restored += 1


class _FakeBackbone:
    name = "vit-mae-base"

    def __init__(self) -> None:
        self.perturber = _FakePerturber()

    def make_perturber(self, geometry: str, master_seed: int = 0):
        self.geometry = geometry
        return self.perturber


@pytest.fixture
def fake_group_env(precision_mod, monkeypatch):
    """Stub every GPU/side-effecting dependency of ``evaluate_group``."""
    data = types.SimpleNamespace(images=None, rows=np.arange(4), n=4)
    monkeypatch.setattr(precision_mod, "load_split_data", lambda *a, **k: data)
    monkeypatch.setattr(precision_mod, "apply_candidate", lambda *a, **k: None)
    monkeypatch.setattr(
        precision_mod, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(
            max_memory_allocated=lambda: 0.0, empty_cache=lambda: None
        ))
    )
    calls = {"n": 0}

    def fake_compute_logits(
        backbone, W, c, images, rows, *, batch_size, bf16, sleep_s, util_target
    ):
        calls["n"] += 1
        rng = np.random.default_rng(calls["n"])
        return rng.normal(size=(len(rows), 2)).astype(np.float32)

    monkeypatch.setattr(precision_mod, "compute_logits", fake_compute_logits)
    return data


def _args(precision_mod, *extra: str):
    args = precision_mod.build_parser().parse_args(
        ["--model", "vit-mae-base", "--dataset", "waterbirds", *extra]
    )
    args.indices = [0, 1]
    args.subset = 4
    return args


def _raise_calibration_error(*a, **k):
    raise CalibrationError("median flip stayed 0.0 at max sigma=1")


@pytest.mark.parametrize(
    ("geometry", "expected", "flag"),
    [
        ("Giso", 4e-4, "--fallback-sigma-giso"),
        ("Grel", 0.0224, "--fallback-sigma-grel"),
    ],
)
def test_precision_fallback_uses_fixed_sigma(
    precision_mod, fake_group_env, monkeypatch, geometry, expected, flag
):
    monkeypatch.setattr(precision_mod, "calibrate_sigma", _raise_calibration_error)
    backbone = _FakeBackbone()
    W = np.zeros((2, 4), dtype=np.float32)
    c = np.zeros(2, dtype=np.float32)

    summary = precision_mod.evaluate_group(
        backbone, W, c, "waterbirds", geometry, _args(precision_mod)
    )

    assert summary["calibration_failed"] is True
    assert summary["sigma_source"] == "fixed_fallback"
    assert summary["sigma"] == pytest.approx(expected)
    calibration = summary["calibration"]
    assert calibration["failed"] is True and calibration["fallback"] is True
    assert calibration["fallback_sigma"] == pytest.approx(expected)
    assert calibration["fallback_flag"] == flag
    assert calibration["error"].startswith("CalibrationError:")
    assert "achieved_median_flip" not in calibration
    # candidates were still evaluated at the fallback sigma
    assert summary["n_candidates"] == 2
    assert len(summary["cosine"]["values"]) == 2
    assert backbone.perturber.restored == 1


def test_unreachable_target_raises_calibration_error_and_falls_back(
    precision_mod, fake_group_env, monkeypatch
):
    """A probe that never flips must raise CalibrationError, not RuntimeError."""
    from psv import calibrate as calibrate_mod

    data = types.SimpleNamespace(images=None, rows=np.arange(4), n=4)
    monkeypatch.setattr(calibrate_mod, "load_split_data", lambda *a, **k: data)
    monkeypatch.setattr(calibrate_mod, "Perturber", lambda *a, **k: object())
    monkeypatch.setattr(calibrate_mod, "apply_candidate", lambda *a, **k: None)
    monkeypatch.setattr(calibrate_mod, "_restore_verify", lambda *a, **k: None)
    monkeypatch.setattr(
        calibrate_mod,
        "compute_logits",
        lambda *a, **k: np.zeros((4, 2), dtype=np.float32),
    )

    class _CalibBackbone(_FakeBackbone):
        hidden_size = 4
        model = object()
        master: dict = {}

    backbone = _CalibBackbone()
    W = np.zeros((2, 4), dtype=np.float32)
    c = np.zeros(2, dtype=np.float32)

    with pytest.raises(CalibrationError, match="target median flip 0.005 not reached"):
        calibrate_mod.calibrate_sigma(
            backbone,
            W,
            c,
            "waterbirds",
            "Giso",
            0.005,
            n_probe=1,
            max_sigma=2e-4,
        )

    summary = precision_mod.evaluate_group(
        backbone, W, c, "waterbirds", "Giso", _args(precision_mod)
    )
    assert summary["calibration_failed"] is True
    assert summary["sigma_source"] == "fixed_fallback"
    assert summary["sigma"] == pytest.approx(4e-4)
    assert summary["calibration"]["error"].startswith("CalibrationError:")


def test_precision_fallback_sigma_is_cli_configurable(
    precision_mod, fake_group_env, monkeypatch
):
    monkeypatch.setattr(precision_mod, "calibrate_sigma", _raise_calibration_error)
    args = _args(precision_mod, "--fallback-sigma-giso", "1.5e-3")
    summary = precision_mod.evaluate_group(
        _FakeBackbone(),
        np.zeros((2, 4), dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        "waterbirds",
        "Giso",
        args,
    )
    assert summary["sigma"] == pytest.approx(1.5e-3)


def test_precision_fallback_defaults_and_only_filter(precision_mod):
    args = precision_mod.build_parser().parse_args([])
    assert args.fallback_sigma_giso == pytest.approx(4e-4)
    assert args.fallback_sigma_grel == pytest.approx(0.0224)
    assert args.only is None

    only = precision_mod.build_parser().parse_args(["--only", "vit-mae-base"])
    assert only.only == ["vit-mae-base"]

    groups = precision_mod._expand_only(
        ["vit-mae-base"],
        models=["dinov2-base", "vit-mae-base"],
        datasets=["waterbirds"],
        geometries=["Giso", "Grel"],
    )
    assert groups == [
        ("vit-mae-base", "waterbirds", "Giso"),
        ("vit-mae-base", "waterbirds", "Grel"),
    ]
    # a literal dataset is honoured even when outside the default pool
    assert precision_mod._expand_only(
        ["vit-mae-base/waterbirds/Giso"],
        models=["vit-mae-base"],
        datasets=[],
        geometries=["Giso", "Grel"],
    ) == [("vit-mae-base", "waterbirds", "Giso")]
    with pytest.raises(SystemExit):
        precision_mod._expand_only(
            ["vit-mae-base/not-a-dataset"],
            models=["vit-mae-base"],
            datasets=["waterbirds"],
            geometries=["Giso"],
        )


def test_precision_run_continues_and_flushes_per_group(
    precision_mod, monkeypatch, tmp_path
):
    groups = [
        ("vit-mae-base", "waterbirds", "Giso"),
        ("vit-mae-base", "waterbirds", "Grel"),
        ("vit-mae-base", "fmow", "Giso"),
    ]
    monkeypatch.setattr(
        precision_mod, "load_backbone", lambda model, device="cuda": object()
    )
    monkeypatch.setattr(
        precision_mod,
        "_fit_head",
        lambda backbone, dataset, max_iter: (
            np.zeros((2, 4), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        precision_mod,
        "torch",
        types.SimpleNamespace(
            cuda=types.SimpleNamespace(empty_cache=lambda: None)
        ),
    )

    def fake_evaluate_group(backbone, W, c, dataset, geometry, args):
        if geometry == "Giso":
            raise RuntimeError("boom before any candidate ran")
        return {
            "model": "vit-mae-base",
            "dataset": dataset,
            "geometry": geometry,
            "status": "ok",
            "sigma": 0.0224,
            "sigma_source": "calibrated",
            "calibration_failed": False,
            "calibration": {"achieved_median_flip": 0.005},
            "cosine": {"mean": 0.99},
            "argmax_agreement": {"mean": 1.0},
            "pass": True,
        }

    monkeypatch.setattr(precision_mod, "evaluate_group", fake_evaluate_group)

    out_path = tmp_path / "precision.json"
    written: list[int] = []
    real_write = precision_mod._write_json

    def spy(path, payload):
        written.append(payload["groups_completed"])
        real_write(path, payload)

    monkeypatch.setattr(precision_mod, "_write_json", spy)

    results = precision_mod._run_groups(
        groups,
        _args(precision_mod),
        out_path,
        record={"config_hash": "test"},
        gpu_start={},
        started=time.time(),
    )

    # every group was attempted, failures recorded instead of aborting
    assert len(results) == 3
    assert [item["status"] for item in results] == ["error", "ok", "error"]
    assert results[0]["error"].startswith("RuntimeError:")
    assert results[1]["pass"] is True
    # the artifact was flushed after each group, not only at the end
    assert written == [1, 2, 3]
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["groups_completed"] == 3
    assert len(payload["group_errors"]) == 2
    assert payload["all_pass"] is False
