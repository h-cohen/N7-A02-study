"""Two-pass evaluator tests (SPEC §9.4, §9.1-§9.2).

Tiny-N GPU smoke on Waterbirds / DINOv2-B (N=8 pairs, ``sel_50``):
resumability, cross-run determinism, the antithetic mirror property,
flip-rate monotonicity in sigma, and base logits vs the cached features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from psv.backbone import load_backbone
from psv.calibrate import CALIBRATION_MASTER_SEED
from psv.config import config_hash
from psv.data import SplitSet, cache_rows, load_split_set, open_cache_memmap
from psv.evaluate import (
    SplitData,
    TwoPassEvaluator,
    _logits_to_fp16,
    _rewards,
    _shard_payload_valid,
    apply_candidate,
    candidate_pairs,
    compute_logits,
    load_split_data,
    reward_config,
    reward_ignore_group_ids,
    signed_noise,
    split_hashes,
    validate_population_master_seed,
)
from psv.metrics import flip_rate, worst_group_accuracy

FEATURE_ROOT = Path("/data/hadar/radnopt-ssl/features")
GPU_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


@pytest.fixture(scope="module")
def backbone():
    return load_backbone("dinov2-base", device="cuda")


def _head(backbone, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dim = backbone.hidden_size
    classes = 2  # Waterbirds
    W = rng.normal(scale=2.0 / np.sqrt(dim), size=(classes, dim)).astype(np.float32)
    c = rng.normal(scale=0.1, size=(classes,)).astype(np.float32)
    return W, c


def _evaluator(
    backbone,
    root: Path,
    *,
    sigma: float = 1e-3,
    shard_size: int = 64,
    master_seed: int = 0,
) -> TwoPassEvaluator:
    W, c = _head(backbone)
    return TwoPassEvaluator(
        backbone,
        W,
        c,
        "waterbirds",
        "Giso",
        sigma,
        master_seed,
        sel_split="sel_50",
        val_split="sel_200",
        batch_size=50,
        shard_size=shard_size,
        sleep_s=0.0,
        run_root=root,
    )


def test_candidate_order() -> None:
    assert candidate_pairs(2) == [(0, 1), (0, -1), (1, 1), (1, -1)]
    with pytest.raises(ValueError):
        candidate_pairs(0)


# ---------------------------------------------------------------------------
# task reward: official FMoW worst-region ignore list (no GPU)
# ---------------------------------------------------------------------------

_FMOW_REGION_NAMES = (
    "Asia",
    "Europe",
    "Africa",
    "Americas",
    "Oceania",
    "Other",
)


def _toy_split(pred: np.ndarray, groups: np.ndarray) -> SplitData:
    """A CPU-only SplitData with labels 0 and logits that realise ``pred``."""
    labels = np.zeros(len(pred), dtype=np.int64)
    return SplitData(
        name="sel",
        cache_key="toy",
        indices=np.arange(len(pred), dtype=np.int64),
        rows=np.arange(len(pred), dtype=np.int64),
        labels=labels,
        groups=np.asarray(groups, dtype=np.int64),
        images=None,  # unused by _rewards
    )


def _toy_logits(pred: np.ndarray) -> np.ndarray:
    """Two-class logits whose argmax is ``pred`` with a finite CE margin."""
    logits = np.zeros((len(pred), 2), dtype=np.float64)
    logits[np.arange(len(pred)), pred] = 5.0
    return logits


def test_fmow_reward_skips_other_region() -> None:
    """'Other' with accuracy 0 must not drag the FMoW task reward to zero."""
    ignore = reward_ignore_group_ids("fmow", _FMOW_REGION_NAMES)
    assert ignore == (5,)

    groups = np.repeat(np.arange(6), 4)
    pred = np.zeros(groups.size, dtype=np.int64)
    pred[groups == 5] = 1  # region 'Other' is entirely wrong
    logits = _toy_logits(pred)
    data = _toy_split(pred, groups)

    task, ce = _rewards(logits, data, ignore_groups=ignore)
    assert task == 1.0
    assert np.isfinite(ce)
    # The official metric is keyed by the ignore list: without it, 'Other'
    # makes the worst region 0.0.
    assert _rewards(logits, data)[0] == 0.0
    assert task == worst_group_accuracy(
        data.labels, pred, groups, ignore_groups=ignore
    )


def test_waterbirds_reward_unchanged() -> None:
    """Waterbirds ignores no group, so the reward is the plain worst group."""
    names = (
        "landbird_on_land",
        "waterbird_on_land",
        "landbird_on_water",
        "waterbird_on_water",
    )
    ignore = reward_ignore_group_ids("waterbirds", names)
    assert ignore == ()

    groups = np.repeat(np.arange(4), 4)
    y = np.zeros(groups.size, dtype=np.int64)
    pred = np.zeros(groups.size, dtype=np.int64)
    # group accuracies: 1.0, 0.5, 0.75, 1.0
    pred[groups == 1] = np.array([0, 0, 1, 1])
    pred[groups == 2] = np.array([0, 0, 0, 1])
    logits = _toy_logits(pred)
    data = _toy_split(pred, groups)

    with_ignore = _rewards(logits, data, ignore_groups=ignore)
    plain = _rewards(logits, data)
    assert with_ignore == plain
    assert with_ignore[0] == 0.5
    assert with_ignore[0] == worst_group_accuracy(y, pred, groups)


def test_reward_ignores_absent_groups() -> None:
    """A group absent from ``sel`` is skipped, never scored as 0 or NaN."""
    ignore = reward_ignore_group_ids("fmow", _FMOW_REGION_NAMES)
    # 'Other' (id 5) is absent; region 3 is the worst present region (0.5).
    groups = np.repeat(np.arange(5), 4)
    pred = np.zeros(groups.size, dtype=np.int64)
    pred[groups == 3] = np.array([0, 0, 1, 1])
    data = _toy_split(pred, groups)

    task, ce = _rewards(_toy_logits(pred), data, ignore_groups=ignore)
    assert np.isfinite(task) and np.isfinite(ce)
    assert task == 0.5
    assert task == _rewards(_toy_logits(pred), data)[0]


def test_reward_ignore_groups_are_in_hashed_config() -> None:
    fmow = reward_config("fmow", _FMOW_REGION_NAMES)
    waterbirds = reward_config("waterbirds", ("a", "b", "c", "d"))
    assert fmow == {
        "reward_metric": "worst_group_accuracy",
        "reward_ignore_groups": [5],
    }
    assert waterbirds["reward_ignore_groups"] == []
    base = {"dataset": "toy", "sigma": 1e-3}
    assert config_hash({**base, **fmow}) != config_hash({**base, **waterbirds})
    with pytest.raises(ValueError):
        reward_config("cifar", ("a", "b"))


# ---------------------------------------------------------------------------
# pass-1 config identity: split content hashes and reserved seed (no GPU)
# ---------------------------------------------------------------------------


def _toy_split_set(sel_hash: str) -> SplitSet:
    return SplitSet(
        dataset="waterbirds",
        seed=0,
        version="toy",
        selection={},
        _splits={
            "sel_50": np.arange(50, dtype=np.int64),
            "sel_200": np.arange(200, dtype=np.int64),
        },
        _sha256={"sel_50": sel_hash, "sel_200": "b" * 64},
    )


def test_pass1_config_hash_includes_split_content() -> None:
    base = {"experiment": "psv-two-pass-pass1", "sigma": 1e-3}
    hashes = split_hashes(_toy_split_set("a" * 64), "sel_50", "sel_200")
    assert hashes == {"sel": "a" * 64, "val": "b" * 64}
    same = split_hashes(_toy_split_set("a" * 64), "sel_50", "sel_200")
    changed = split_hashes(_toy_split_set("c" * 64), "sel_50", "sel_200")
    assert config_hash({**base, "split_sha256": hashes}) == config_hash(
        {**base, "split_sha256": same}
    )
    # Same split sizes, different content -> a different pass-1 run.
    assert config_hash({**base, "split_sha256": hashes}) != config_hash(
        {**base, "split_sha256": changed}
    )
    with pytest.raises(KeyError):
        split_hashes(_toy_split_set("a" * 64), "nope", "sel_200")


def test_population_seed_rejects_calibration_seed() -> None:
    assert validate_population_master_seed(0) == 0
    assert validate_population_master_seed(20260101) == 20260101
    with pytest.raises(ValueError, match="reserved"):
        validate_population_master_seed(CALIBRATION_MASTER_SEED)
    with pytest.raises(ValueError):
        validate_population_master_seed(-1)


def _shard_payload(
    candidates: list[tuple[int, int]], n_sel: int = 50, n_classes: int = 2
) -> dict[str, np.ndarray]:
    return {
        "indices": np.array([i for i, _ in candidates], dtype=np.int64),
        "signs": np.array([s for _, s in candidates], dtype=np.int64),
        "sel_logits": np.zeros(
            (len(candidates), n_sel, n_classes), dtype=np.float16
        ),
        "rewards": np.zeros((len(candidates), 4), dtype=np.float32),
        "config_hash": np.array("0" * 64),
    }


def _valid(payload: dict[str, np.ndarray], candidates) -> bool:
    return _shard_payload_valid(
        payload,
        candidates=candidates,
        config_hash="0" * 64,
        n_sel=50,
        n_classes=2,
    )


def test_shard_validity_requires_finite_sel_logits() -> None:
    candidates = candidate_pairs(1)
    payload = _shard_payload(candidates)
    assert _valid(payload, candidates)
    bad_logits = payload["sel_logits"].copy()
    bad_logits[0, 0, 0] = np.inf
    payload["sel_logits"] = bad_logits
    assert not _valid(payload, candidates)


def test_fp16_cast_rejects_overflow() -> None:
    z = np.zeros((2, 2), dtype=np.float32)
    z[0, 1] = 70_000.0
    with pytest.raises(ValueError, match="fp16"):
        _logits_to_fp16(z)
    # The largest finite fp16 value itself is allowed.
    edge = _logits_to_fp16(np.array([[65504.0]], dtype=np.float32))
    assert edge.dtype == np.float16 and np.isfinite(edge).all()
    with pytest.raises(ValueError, match="non-finite"):
        _logits_to_fp16(np.array([np.nan], dtype=np.float32))


@GPU_ONLY
def test_sigma_zero_matches_cached_features(backbone, tmp_path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        _evaluator(backbone, tmp_path, master_seed=CALIBRATION_MASTER_SEED)
    evaluator = _evaluator(backbone, tmp_path, sigma=0.0)
    assert set(evaluator.config["split_sha256"]) == {"sel", "val"}
    assert evaluator.config["split_sha256"]["sel"] == evaluator.split_set.sha256(
        "sel_50"
    )
    assert evaluator.reward_ignore_groups == ()
    assert evaluator.config["reward_ignore_groups"] == []
    assert evaluator.config["reward_metric"] == "worst_group_accuracy"
    base = evaluator.base_logits("sel_50")
    assert base.dtype == np.float32 and base.shape == (50, 2)

    features = np.load(FEATURE_ROOT / "dinov2-base" / "waterbirds_sel_50.npy")
    expected = features @ evaluator.W.T + evaluator.c
    assert features.shape == (50, backbone.hidden_size)
    assert np.max(np.abs(base - expected)) <= 1e-3

    report = evaluator.run_pass1(1)
    assert report.complete and report.n_candidates == 2
    shard = evaluator.load_pass1(1)
    assert shard.sel_logits.dtype == np.float16
    assert shard.sel_logits.shape == (2, 50, 2)
    # sigma=0 candidates are the base model; stored logits are fp16, so the
    # agreement bound is one fp16 ulp at these logit magnitudes (~1e-2).
    assert np.max(np.abs(shard.sel_logits.astype(np.float32) - expected)) <= 1e-2
    assert np.array_equal(shard.sel_logits[0], shard.sel_logits[1])
    assert np.isfinite(shard.rewards).all()
    assert shard.rewards.shape == (2, 4)
    for name, param in evaluator.perturber.params.items():
        assert torch.equal(param.detach(), evaluator.perturber.master[name]), name


@GPU_ONLY
def test_antithetic_mirror_and_apply(backbone, tmp_path) -> None:
    evaluator = _evaluator(backbone, tmp_path, sigma=5e-3)
    perturber = evaluator.perturber
    names = perturber.master.keys()
    pick = [next(iter(names))] + [
        name for name in names if perturber.master[name].ndim == 2
    ][:2]
    for name in pick:
        eps_plus = signed_noise(perturber, 3, 1, name)
        eps_minus = signed_noise(perturber, 3, -1, name)
        assert torch.equal(eps_plus, -eps_minus), name

    sigma = 5e-3
    apply_candidate(perturber, 3, 1, sigma)
    plus = {n: p.detach().clone() for n, p in perturber.params.items()}
    apply_candidate(perturber, 3, -1, sigma)
    minus = {n: p.detach().clone() for n, p in perturber.params.items()}
    for name in pick:
        scale = perturber.scales[name]
        if scale == 0.0:
            continue
        eps = signed_noise(perturber, 3, 1, name)
        expected_plus = perturber.master[name] + (sigma * scale) * eps
        expected_minus = perturber.master[name] + (sigma * scale) * (-eps)
        assert torch.equal(plus[name], expected_plus), name
        assert torch.equal(minus[name], expected_minus), name

    perturber.restore()
    for name, param in perturber.params.items():
        assert torch.equal(param.detach(), perturber.master[name]), name


@GPU_ONLY
def test_flip_rate_monotone_in_sigma(backbone) -> None:
    data = load_split_data("waterbirds", "sel_50")
    W, c = _head(backbone)
    perturber = backbone.make_perturber("Giso", master_seed=0)
    perturber.restore()
    base = compute_logits(
        backbone, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0
    )
    sigmas = (0.0, 1e-4, 3e-4, 1e-3, 3e-3)
    means: list[float] = []
    medians: list[float] = []
    try:
        for sigma in sigmas:
            flips = []
            for index in range(8):
                apply_candidate(perturber, index, 1, sigma)
                logits = compute_logits(
                    backbone, W, c, data.images, data.rows, batch_size=50, sleep_s=0.0
                )
                flips.append(flip_rate(base, logits))
            means.append(float(np.mean(flips)))
            medians.append(float(np.median(flips)))
    finally:
        perturber.restore()
    assert means[0] == 0.0 and medians[0] == 0.0
    assert all(b > a for a, b in zip(means, means[1:])), means
    assert all(b >= a for a, b in zip(medians, medians[1:])), medians
    print(f"mean flip rates by sigma {sigmas}: {[round(x, 4) for x in means]}")
    print(f"median flip rates by sigma {sigmas}: {[round(x, 4) for x in medians]}")


@GPU_ONLY
def test_resumable_and_deterministic(backbone, tmp_path) -> None:
    n_pairs = 4
    root = tmp_path / "resume"
    first = _evaluator(backbone, root, shard_size=3)
    partial = first.run_pass1(n_pairs, stop_after_shards=1)
    assert not partial.complete
    assert partial.n_computed == 1 and partial.n_skipped == 0
    shard_zero = first.shard_path(0)
    before = np.load(shard_zero)["sel_logits"].copy()

    second = _evaluator(backbone, root, shard_size=3)
    resumed = second.run_pass1(n_pairs)
    assert resumed.complete
    assert resumed.n_skipped == 1 and resumed.n_computed == 2
    after = np.load(shard_zero)["sel_logits"]
    assert np.array_equal(before, after), "resume must not rewrite finished shards"

    fresh = _evaluator(backbone, tmp_path / "fresh", shard_size=3)
    reference = fresh.run_pass1(n_pairs)
    assert reference.complete and reference.n_computed == 3
    for shard in range(resumed.n_shards):
        a = np.load(second.shard_path(shard))
        b = np.load(fresh.shard_path(shard))
        assert np.array_equal(a["indices"], b["indices"])
        assert np.array_equal(a["signs"], b["signs"])
        assert np.array_equal(a["sel_logits"], b["sel_logits"])
        assert np.array_equal(a["rewards"], b["rewards"])

    # fp32 determinism of the same candidate through two independent instances.
    z1 = second.candidate_logits(2, -1, "sel_50")
    z2 = fresh.candidate_logits(2, -1, "sel_50")
    assert np.array_equal(z1, z2)

    # A corrupt existing shard is refused rather than silently overwritten.
    third = _evaluator(backbone, tmp_path / "corrupt", shard_size=3)
    third.run_pass1(1, stop_after_shards=1)
    third.shard_path(1).write_bytes(b"not an npz")
    with pytest.raises(RuntimeError):
        third.run_pass1(n_pairs)


@GPU_ONLY
def test_pass2_guard_storage_and_base(backbone, tmp_path) -> None:
    evaluator = _evaluator(backbone, tmp_path, sigma=1e-3)
    members = [(0, 1), (0, -1)]
    with pytest.raises(PermissionError):
        evaluator.run_pass2(members, ["test"], frozen_config_hash=None)  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        evaluator.run_pass2(members, ["test"], frozen_config_hash="not-a-hash")
    with pytest.raises(KeyError):
        evaluator.run_pass2(members, ["sel"], frozen_config_hash="0" * 64)

    frozen = "0" * 64
    result = evaluator.run_pass2(
        members, ["test"], frozen_config_hash=frozen, limit=20
    )
    assert result.members == ((0, 1), (0, -1))
    assert result.splits == ("test",)
    assert result.base_logits["test"].shape == (20, 2)
    assert result.member_logits["test"].shape == (2, 20, 2)
    assert np.isfinite(result.base_logits["test"]).all()
    assert np.isfinite(result.member_logits["test"]).all()
    assert result.images_processed == 3 * 20

    again = evaluator.run_pass2(
        members, ["test"], frozen_config_hash=frozen, limit=20
    )
    assert again.images_processed == 0
    assert np.array_equal(again.base_logits["test"], result.base_logits["test"])
    assert np.array_equal(again.member_logits["test"], result.member_logits["test"])

    # Guarded base access returns the same first 20 rows as the pass-2 base.
    data = evaluator.split_data("test", frozen_config_hash=frozen)
    direct = compute_logits(
        backbone,
        evaluator.W,
        evaluator.c,
        data.images,
        data.rows[:20],
        batch_size=50,
        sleep_s=0.0,
    )
    assert np.array_equal(direct, result.base_logits["test"])


@GPU_ONLY
def test_val_rows_come_from_the_right_cache(backbone, tmp_path) -> None:
    evaluator = _evaluator(backbone, tmp_path, sigma=0.0)
    split_set = load_split_set("waterbirds")
    indices = split_set.indices("sel_200")
    rows = cache_rows("waterbirds", "train", indices)
    images = open_cache_memmap("waterbirds", "train")
    direct = compute_logits(
        backbone,
        evaluator.W,
        evaluator.c,
        images,
        rows,
        batch_size=50,
        sleep_s=0.0,
    )
    assert np.array_equal(direct, evaluator.base_logits("sel_200"))
