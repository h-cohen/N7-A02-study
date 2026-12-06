"""Build and write deterministic Phase-0 split files under ``splits/``."""

from __future__ import annotations

import argparse
import json

import numpy as np

from psv.data import (
    SUPPORTED_DATASETS,
    build_splits,
    load_dataset_info,
    save_split_set,
)


def _summary(dataset: str, splits) -> dict[str, object]:
    info = load_dataset_info(dataset)
    summary: dict[str, object] = {}
    for name in splits.split_names:
        indices = splits._splits[name]
        group_counts = np.bincount(
            info.group_ids[indices], minlength=len(info.group_names)
        )
        summary[name] = {
            "count": int(len(indices)),
            "groups": {
                group_name: int(count)
                for group_name, count in zip(info.group_names, group_counts)
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        default=None,
        choices=list(SUPPORTED_DATASETS),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for dataset in args.datasets or list(SUPPORTED_DATASETS):
        split_set = build_splits(dataset, seed=args.seed)
        path = save_split_set(split_set)
        summary = _summary(dataset, split_set)
        print(f"{dataset}: wrote {path}")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
