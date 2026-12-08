"""Tests for the B3 refit-head arm (SPEC §6.2, §9.4).

CPU tests cover the deterministic stratified train subset, selection
ordering/tie-break, fixed-L2 refit heads, vote metrics and shard validation.
The GPU test runs a tiny B3 pass 1 (1 shard size, 2 candidates) on Waterbirds
``sel_50`` with a 64-example train subset, checks resumability and that the
refit heads differ between candidates, then exercises guarded pass 2.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from psv.backbone import load_backbone
from psv.config import config_hash
from psv.data import SPLITS_DIR, load_split_set
from psv.metrics import accuracy, plurality_vote
from psv.refit import (
    B3_SUBSET_SIZE,
    RefitEvaluator,
    _shard_valid,
    build_train_subset,
    ensure_train_subset,
    fit_head_fixed_l2,
    head_logits,
    indices_sha256,
    load_train_subset,
    rank_candidates,
    save_train_subset,
    subset_file,
    vote_metrics,
)

GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


@pytest.fixture
def splits_copy(tmp_path: Path) -> Path:
    for name in ("waterbirds.json", "fmow.json"):
        shutil.copy(SPLITS_DIR / name, tmp_path / name)
    return tmp_path


# ---------------------------------------------------------------------------
# deterministic stratified train subset
# ---------------------------------------------------------------------------


def test_waterbirds_subset_is_deterministic_and_disjoint(splits_copy: Path) -> None:
    first = build_train_subset(
        "waterbirds", size=B3_SUBSET_SIZE, seed=0, splits_dir=splits_copy
    )
    second = build_train_subset(
        "waterbirds", size=B3_SUBSET_SIZE, seed=0, splits_dir=splits_copy
    )
    assert first == second
    indices = np.asarray(first["indices"], dtype=np.int64)
    # Waterbirds has fewer than 5,000 train examples: the cap clamps.
    split_set = load_split_set("waterbirds", splits_dir=splits_copy)
    train = split_set.indices("train")
    assert first["size"] == len(train) < B3_SUBSET_SIZE
    assert np.array_equal(indices, np.sort(indices)) and len(
        np.unique(indices)
    ) == len(indices)
    assert np.all(np.isin(indices, train))
    assert not np.intersect1d(indices, split_set.indices("sel")).size

    path = save_train_subset(first, splits_dir=splits_copy)
    assert path == subset_file("waterbirds", splits_copy)
    loaded, payload = load_train_subset(
        "waterbirds", size=B3_SUBSET_SIZE, seed=0, splits_dir=splits_copy
    )
    assert np.array_equal(loaded, indices)
    assert payload["content_sha256"] == first["content_sha256"]
    assert indices_sha256(loaded) == first["sha256"]

    # A different seed changes the ordering inside strata.
    other = build_train_subset(
        "waterbirds", size=500, seed=1, splits_dir=splits_copy
    )
    assert other["sha256"] != build_train_subset(
        "waterbirds", size=500, seed=0, splits_dir=splits_copy
    )["sha256"]


def test_fmow_subset_is_region_class_stratified(splits_copy: Path) -> None:
    size = 1_000
    payload = build_train_subset("fmow", size=size, seed=0, splits_dir=splits_copy)
    assert payload["strata_mode"] == "region_x_class"
    assert payload["size"] == size
    indices = np.asarray(payload["indices"], dtype=np.int64)
    assert len(np.unique(indices)) == size
    split_set = load_split_set("fmow", splits_dir=splits_copy)
    train = split_set.indices("train")
    assert np.all(np.isin(indices, train))
    assert not np.intersect1d(indices, split_set.indices("sel")).size

    # region quotas proportional to the official train region counts
    from psv.data import load_dataset_info

    info = load_dataset_info("fmow")
    train_regions = info.group_ids[train]
    region_counts = np.bincount(train_regions, minlength=len(info.group_names))
    expected = size * region_counts / region_counts.sum()
    got = np.bincount(info.group_ids[indices], minlength=len(info.group_names))
    assert got.sum() == size
    assert np.max(np.abs(got - expected)) <= len(info.group_names) * 70


def test_subset_loader_rejects_tampering(splits_copy: Path) -> None:
    payload = build_train_subset("waterbirds", size=500, splits_dir=splits_copy)
    save_train_subset(payload, splits_dir=splits_copy)
    path = subset_file("waterbirds", splits_copy)
    with pytest.raises(ValueError):
        load_train_subset("waterbirds", size=500, seed=1, splits_dir=splits_copy)
    with pytest.raises(ValueError):
        load_train_subset("waterbirds", size=499, seed=0, splits_dir=splits_copy)

    broken = dict(payload)
    broken["indices"] = list(payload["indices"])[:-1]
    path.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="content sha256"):
        load_train_subset("waterbirds", size=500, seed=0, splits_dir=splits_copy)

    ensure = ensure_train_subset(
        "waterbirds", size=500, seed=0, splits_dir=splits_copy, rebuild=True
    )
    assert ensure[1]["size"] == 500


# ---------------------------------------------------------------------------
# selection, vote and heads
# ---------------------------------------------------------------------------


def test_rank_candidates_task_then_ce() -> None:
    rewards = np.array(
        [
            [0.5, 2.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0],
            [0.7, 3.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    order = rank_candidates(rewards)
    assert order.tolist() == [2, 1, 3, 0]  # stable for the exact tie at index 1/3
    with pytest.raises(ValueError):
        rank_candidates(np.array([[np.nan, 1.0, 0.0, 0.0]]))


def test_vote_metrics_k1_matches_argmax() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1, 40, 3))
    labels = rng.integers(0, 3, size=40)
    groups = np.repeat(np.arange(4), 10)
    out = vote_metrics(z, labels, groups)
    assert out["vote_accuracy"] == pytest.approx(
        accuracy(labels, plurality_vote(z))
    )
    assert out["vote_task"] == pytest.approx(out["logit_avg_task"])
    assert 0.0 <= out["vote_task"] <= 1.0


def test_fit_head_fixed_l2_deterministic_and_shrinks() -> None:
    rng = np.random.default_rng(0)
    n, dim, classes = 600, 12, 3
    X = rng.normal(size=(n, dim)).astype(np.float32)
    y = rng.integers(0, classes, size=n)
    X[y == 0, 0] += 3.0
    X[y == 1, 1] += 3.0
    X[y == 2, 2] += 3.0
    weak = fit_head_fixed_l2(X, y, 1e-6, classes, device="cpu", max_iter=100)
    weak2 = fit_head_fixed_l2(X, y, 1e-6, classes, device="cpu", max_iter=100)
    strong = fit_head_fixed_l2(X, y, 10.0, classes, device="cpu", max_iter=100)
    assert np.array_equal(weak.W, weak2.W) and np.array_equal(weak.c, weak2.c)
    assert weak.W.shape == (classes, dim) and weak.c.shape == (classes,)
    assert weak.train_acc > 0.9
    assert strong.weight_norm < weak.weight_norm
    assert np.isfinite(head_logits(weak, X)).all()


def test_shard_validity_checks_heads_and_finiteness() -> None:
    candidates = [(0, 1), (1, 1)]
    n_sel, n_classes, dim = 5, 3, 4
    payload = {
        "indices": np.array([0, 1], dtype=np.int64),
        "signs": np.array([1, 1], dtype=np.int64),
        "sel_logits": np.zeros((2, n_sel, n_classes), dtype=np.float16),
        "rewards": np.zeros((2, 4), dtype=np.float32),
        "heads_W": np.zeros((2, n_classes, dim), dtype=np.float32),
        "heads_c": np.zeros((2, n_classes), dtype=np.float32),
        "head_stats": np.zeros((2, 4), dtype=np.float32),
        "config_hash": np.array("0" * 64),
    }
    kwargs = dict(
        candidates=candidates,
        config_hash="0" * 64,
        n_sel=n_sel,
        n_classes=n_classes,
        dim=dim,
    )
    assert _shard_valid(payload, **kwargs)
    bad = dict(payload)
    bad["heads_W"] = np.zeros((2, n_classes, dim + 1), dtype=np.float32)
    assert not _shard_valid(bad, **kwargs)
    bad = dict(payload)
    bad["rewards"] = np.full((2, 4), np.nan, dtype=np.float32)
    assert not _shard_valid(bad, **kwargs)


# ---------------------------------------------------------------------------
# GPU smoke: tiny pass 1 + guarded pass 2
# ---------------------------------------------------------------------------


def _head(backbone, seed: int = 0):
    rng = np.random.default_rng(seed)
    dim = backbone.hidden_size
    W = rng.normal(scale=2.0 / np.sqrt(dim), size=(2, dim)).astype(np.float32)
    c = rng.normal(scale=0.1, size=(2,)).astype(np.float32)
    return W, c


@GPU_ONLY
def test_b3_pass1_resume_and_pass2(splits_copy: Path) -> None:
    backbone = load_backbone("dinov2-base", device="cuda")
    subset, payload = ensure_train_subset(
        "waterbirds", size=B3_SUBSET_SIZE, splits_dir=splits_copy
    )
    subset = subset[:64]
    W, c = _head(backbone)
    kwargs = dict(
        subset_indices=subset,
        subset_sha256=indices_sha256(subset),
        subset_file_sha256=payload["content_sha256"],
        sel_split="sel_50",
        val_split="sel_200",
        batch_size=50,
        shard_size=1,
        head_max_iter=60,
        run_root=splits_copy / "runs",
    )
    candidates = [(0, 1), (1, 1)]
    first = RefitEvaluator(
        backbone, "waterbirds", 1e-3, 0, 1e-3, W, c, **kwargs
    )
    assert np.isfinite(list(first.base_metrics.values())).all()
    partial = first.run_pass1(candidates, stop_after_shards=1)
    assert partial.n_computed == 1 and not partial.complete

    second = RefitEvaluator(
        backbone, "waterbirds", 1e-3, 0, 1e-3, W, c, **kwargs
    )
    assert second.config_hash == first.config_hash
    report = second.run_pass1(candidates)
    assert report.complete and report.n_skipped == 1 and report.n_computed == 1
    shard = second.load_pass1(candidates)
    assert shard.sel_logits.dtype == np.float16
    assert shard.sel_logits.shape == (2, 50, 2)
    assert shard.heads_W.shape == (2, 2, backbone.hidden_size)
    assert np.isfinite(shard.rewards).all()
    # Refit heads must differ between the two perturbations.
    assert not np.array_equal(shard.heads_W[0], shard.heads_W[1])
    order = rank_candidates(shard.rewards)
    assert sorted(order.tolist()) == [0, 1]
    for name, param in second.perturber.params.items():
        assert torch.equal(param.detach(), second.perturber.master[name]), name

    members = [candidates[int(j)] for j in order[:2]]
    member_W = shard.heads_W[order]
    member_c = shard.heads_c[order]
    with pytest.raises(PermissionError):
        second.run_pass2(
            members, member_W, member_c, ["test"], frozen_config_hash="bad"
        )
    result = second.run_pass2(
        members,
        member_W,
        member_c,
        ["test"],
        frozen_config_hash=second.config_hash,
        limit=10,
    )
    assert result.member_logits["test"].shape == (2, 10, 2)
    assert result.base_logits["test"].shape == (10, 2)
    assert result.b0_logits["test"].shape == (10, 2)
    assert np.isfinite(result.member_logits["test"]).all()
    out = vote_metrics(
        result.member_logits["test"],
        np.zeros(10, dtype=np.int64),
        np.zeros(10, dtype=np.int64),
    )
    assert 0.0 <= out["vote_task"] <= 1.0
    for name, param in second.perturber.params.items():
        assert torch.equal(param.detach(), second.perturber.master[name]), name
