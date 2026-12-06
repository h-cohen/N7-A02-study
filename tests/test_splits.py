"""Phase-0 split tests: stratification, disjointness, reproducibility, guard."""

from __future__ import annotations

import numpy as np
import pytest

from psv.data import (
    SEED,
    WATERBIRDS_NESTED_SEL,
    build_splits,
    load_dataset_info,
    load_official_dataset,
    load_split_set,
)

FROZEN_HASH = "0" * 64


@pytest.fixture(scope="session")
def waterbirds():
    return load_dataset_info("waterbirds"), load_split_set("waterbirds")


@pytest.fixture(scope="session")
def fmow():
    return load_dataset_info("fmow"), load_split_set("fmow")


def _official(name: str, split: str) -> np.ndarray:
    ds = load_official_dataset(name)
    return np.flatnonzero(np.asarray(ds.split_array) == ds.split_dict[split])


def _stratification_error(
    group_ids: np.ndarray, selected: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    n_groups = int(group_ids.max()) + 1
    selected_counts = np.bincount(group_ids[selected], minlength=n_groups).astype(float)
    reference_counts = np.bincount(group_ids[reference], minlength=n_groups).astype(float)
    expected = len(selected) * reference_counts / reference_counts.sum()
    return selected_counts - expected


def _assert_stratified(
    group_ids: np.ndarray,
    selected: np.ndarray,
    reference: np.ndarray,
    tol: float = 1.0,
) -> None:
    error = _stratification_error(group_ids, selected, reference)
    assert np.all(np.abs(error) <= tol + 1e-9), error


def test_waterbirds_sel_stratified(waterbirds):
    info, splits = waterbirds
    train = _official("waterbirds", "train")
    timestamps = {}
    for name in ("sel", *[f"sel_{k}" for k in WATERBIRDS_NESTED_SEL]):
        selected = splits.indices(name)
        timestamps[name] = len(selected)
        _assert_stratified(info.group_ids, selected, train)
    assert timestamps == {
        "sel": 1_000,
        "sel_50": 50,
        "sel_200": 200,
        "sel_1000": 1_000,
    }
    # Reportable counts (four Waterbirds groups).
    for name in ("sel_50", "sel_200", "sel"):
        counts = np.bincount(info.group_ids[splits.indices(name)], minlength=4)
        assert counts.sum() == len(splits.indices(name))
        print(f"Waterbirds {name} group counts: {counts.tolist()}")


def test_fmow_sel_stratified(fmow):
    info, splits = fmow
    train = _official("fmow", "train")
    selected = splits.indices("sel")
    assert len(selected) == 5_000
    # Regions are the six official WILDS regions; tolerance is one example.
    _assert_stratified(info.group_ids, selected, train)
    counts = np.bincount(info.group_ids[selected], minlength=6)
    assert counts.sum() == 5_000
    print(f"FMoW sel region counts: {counts.tolist()}")
    modes = splits.selection["region_modes"]
    assert set(modes) == set(info.group_names)
    assert any(meta["mode"] == "region_x_class" for meta in modes.values())
    assert all(meta["quota"] > 0 for meta in modes.values())
    assert sum(meta["quota"] for meta in modes.values()) == 5_000


def test_fmow_class_representation_where_possible(fmow):
    info, splits = fmow
    train = _official("fmow", "train")
    sel = splits.indices("sel")
    modes = splits.selection["region_modes"]
    for region_id, region_name in enumerate(info.group_names):
        meta = modes[region_name]
        if meta["mode"] != "region_x_class":
            continue
        train_region = train[info.group_ids[train] == region_id]
        sel_region = sel[info.group_ids[sel] == region_id]
        train_classes = set(info.labels[train_region].tolist())
        sel_classes = set(info.labels[sel_region].tolist())
        assert sel_classes == train_classes, (region_name, len(sel_classes))
        train_counts = np.bincount(info.labels[train_region], minlength=info.num_classes)
        sel_counts = np.bincount(info.labels[sel_region], minlength=info.num_classes)
        assert np.all(sel_counts <= train_counts), region_name
        assert np.all(sel_counts[train_counts > 0] >= 1), region_name


def test_train_sel_disjoint_and_partition_waterbirds(waterbirds):
    _, splits = waterbirds
    official_train = _official("waterbirds", "train")
    sel = splits.indices("sel")
    rest = splits.indices("train")
    assert np.intersect1d(rest, sel).size == 0
    assert np.array_equal(np.sort(np.concatenate([sel, rest])), official_train)
    assert len(sel) + len(rest) == len(official_train)


def test_train_sel_disjoint_and_partition_fmow(fmow):
    _, splits = fmow
    official_train = _official("fmow", "train")
    sel = splits.indices("sel")
    rest = splits.indices("train")
    assert np.intersect1d(rest, sel).size == 0
    assert np.array_equal(np.sort(np.concatenate([sel, rest])), official_train)
    assert len(sel) + len(rest) == len(official_train)


@pytest.mark.parametrize("dataset", ["waterbirds", "fmow"])
def test_all_splits_pairwise_disjoint(dataset):
    info, splits = load_dataset_info(dataset), load_split_set(dataset)
    available = splits.split_names
    test_name = "id_test" if "id_test" in available else "test"
    # Nested sel_* aliases are subsets of sel by design; compare the partition
    # splits only, then check nesting in test_waterbirds_nested_subsets.
    partition = ("train", "val", "sel")
    arrays = {name: splits.indices(name) for name in partition}
    arrays[test_name] = splits.test_indices(FROZEN_HASH, split=test_name)
    names = list(arrays)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = np.intersect1d(arrays[left], arrays[right])
            assert overlap.size == 0, (dataset, left, right, overlap[:5])
    assert all(a.min() >= 0 and a.max() < len(info.labels) for a in arrays.values())


@pytest.mark.parametrize("dataset", ["waterbirds", "fmow"])
def test_reproducible_from_seed_zero(dataset):
    committed = load_split_set(dataset)
    rebuilt = build_splits(dataset, seed=SEED)
    assert rebuilt.seed == committed.seed == 0
    assert rebuilt.split_names == committed.split_names
    for name in committed.split_names:
        if name in ("test", "id_test"):
            a = committed.test_indices(FROZEN_HASH, split=name)
            b = rebuilt.test_indices(FROZEN_HASH, split=name)
        else:
            a = committed.indices(name)
            b = rebuilt.indices(name)
        assert np.array_equal(a, b), (dataset, name)
        assert committed.sha256(name) == rebuilt.sha256(name), (dataset, name)


def test_test_guard_waterbirds(waterbirds):
    _, splits = waterbirds
    with pytest.raises(PermissionError):
        splits.indices("test")
    for bad in ("", "not-a-hash", "A" * 64, "0" * 63, "0" * 65):
        with pytest.raises(PermissionError):
            splits.test_indices(bad)
    guarded = splits.test_indices(FROZEN_HASH)
    assert np.array_equal(guarded, _official("waterbirds", "test"))


def test_test_guard_fmow_includes_id_test(fmow):
    _, splits = fmow
    for name in ("test", "id_test"):
        with pytest.raises(PermissionError):
            splits.indices(name)
        with pytest.raises(PermissionError):
            splits.test_indices("")
        assert np.array_equal(
            splits.test_indices(FROZEN_HASH, split=name), _official("fmow", name)
        )
    assert np.array_equal(splits.indices("val"), _official("fmow", "id_val"))


def test_waterbirds_nested_subsets(waterbirds):
    _, splits = waterbirds
    sel_50 = set(splits.indices("sel_50").tolist())
    sel_200 = set(splits.indices("sel_200").tolist())
    sel_1000 = set(splits.indices("sel_1000").tolist())
    sel = set(splits.indices("sel").tolist())
    assert len(sel_50) == 50
    assert len(sel_200) == 200
    assert len(sel_1000) == 1_000
    assert sel_50 < sel_200 < sel_1000
    assert sel_1000 == sel
