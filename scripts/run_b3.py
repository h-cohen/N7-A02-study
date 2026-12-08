"""Arm B3 driver: refit-head full-weight PSV (SPEC.md §6.2, §9.4).

Runs pass 1 (refit a head per candidate on the fixed <=5,000-example ``train``
subset; score ``sel``/``val``) and pass 2 (guarded test logits for the top-50
members with their own heads, the Stage-1 head and the B0 refit on the same
subset).  Selection is task reward on ``sel`` with CE tie-break, K in
{1,5,10,25,50}, plurality vote.

Real run (fixed calibrated radius, one GPU; long -> nohup):
  CUDA_VISIBLE_DEVICES=4 nohup scripts/run.sh scripts/run_b3.py \
      --model dinov2-base --dataset waterbirds --sigma 1.2e-3 \
      > /data/hadar/radnopt-ssl/logs/b3_waterbirds.log 2>&1 &

Dry run (dirty tree allowed, no test splits, N=4 on Waterbirds sel_50):
  scripts/run.sh scripts/run_b3.py --dry-run --gpu 4
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# GPU selection must happen before torch is imported (CUDA_VISIBLE_DEVICES).
# ---------------------------------------------------------------------------


def _argv_value(argv: list[str], name: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def _bootstrap_gpu(argv: list[str]) -> None:
    """Pick one GPU: lowest utilisation with >= 20 GB free, unless pinned."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    requested = _argv_value(argv, "--gpu")
    physical: int | None = None
    if requested is not None and requested not in ("auto", ""):
        physical = int(requested)
    else:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        candidates: list[tuple[int, int, int]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            index, util, total, used = (int(p) for p in parts)
            free = total - used
            if free >= 20 * 1024:
                candidates.append((util, -free, index))
        if candidates:
            physical = sorted(candidates)[0][2]
    if physical is None:
        print("[gpu] no GPU with >=20 GB free found; refusing to continue", flush=True)
        raise SystemExit(2)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical)
    print(f"[gpu] CUDA_VISIBLE_DEVICES={physical}", flush=True)


_bootstrap_gpu(sys.argv)

import torch  # noqa: E402

from psv.backbone import MODEL_IDS, load_backbone  # noqa: E402
from psv.config import PROJECT_ROOT, build_run_record  # noqa: E402
from psv.data import load_dataset_info  # noqa: E402
from psv.evaluate import load_split_data  # noqa: E402
from psv.refit import (  # noqa: E402
    B3_GEOMETRY,
    B3_SUBSET_SIZE,
    K_VALUES,
    ensure_base_head,
    ensure_train_subset,
    indices_sha256,
    rank_candidates,
    RefitEvaluator,
    subset_file,
    vote_metrics,
)

RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.jsonl"
DRY_TARGET = 0.005
DRY_MODEL = "dinov2-base"
DRY_DATASET = "waterbirds"
GPU_BUDGET_GB = 10.0


def append_result(record: dict, path: Path | None = None) -> None:
    path = RESULTS_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=str)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(handle.tell() - 1)
                if handle.read(1) != "\n":
                    handle.write("\n")
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _clamp_ks(n: int) -> tuple[int, ...]:
    ks = tuple(k for k in K_VALUES if k <= n)
    if not ks:
        ks = (1,)
    if n not in ks:
        ks = ks + (n,)
    return ks


def _test_metrics(
    result,
    evaluator: RefitEvaluator,
    members: list[tuple[int, int]],
    ks: tuple[int, ...],
    frozen_hash: str,
) -> dict:
    info = load_dataset_info(evaluator.dataset)
    out: dict[str, dict] = {}
    for split in result.splits:
        data = load_split_data(
            evaluator.dataset,
            split,
            split_set=evaluator.split_set,
            info=info,
            frozen_config_hash=frozen_hash,
        )
        entry: dict[str, object] = {
            "base": vote_metrics(
                result.base_logits[split][None, ...],
                data.labels,
                data.groups,
                ignore_groups=evaluator.reward_ignore_groups,
            ),
            "b0_refit": vote_metrics(
                result.b0_logits[split][None, ...],
                data.labels,
                data.groups,
                ignore_groups=evaluator.reward_ignore_groups,
            ),
            "ks": {},
        }
        for k in ks:
            entry["ks"][str(k)] = vote_metrics(
                result.member_logits[split][:k],
                data.labels,
                data.groups,
                ignore_groups=evaluator.reward_ignore_groups,
            )
        out[split] = entry
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--gpu", default="auto", help="physical GPU index or 'auto'")
    parser.add_argument("--model", default=DRY_MODEL, choices=sorted(MODEL_IDS))
    parser.add_argument("--dataset", default=DRY_DATASET, choices=("waterbirds", "fmow"))
    parser.add_argument("--sigma", type=float, default=None, help="calibrated radius")
    parser.add_argument("--master-seed", type=int, default=20260101)
    parser.add_argument("--sel-split", default=None)
    parser.add_argument("--val-split", default=None)
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="limit the fixed <=5,000 subset (dry-run/debug only)",
    )
    parser.add_argument("--n-candidates", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--head-max-iter", type=int, default=200)
    parser.add_argument("--probe-max-iter", type=int, default=200)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--precision-gate-passed",
        action="store_true",
        help="allow bf16 forwards (SPEC §9.3)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dry = bool(args.dry_run)
    if dry:
        args.model = DRY_MODEL
        args.dataset = DRY_DATASET
        args.sel_split = args.sel_split or "sel_50"
        args.val_split = args.val_split or "sel_200"
        args.n_candidates = args.n_candidates or 4
        args.subset_size = args.subset_size or 256
        args.probe_max_iter = min(args.probe_max_iter, 60)
        args.head_max_iter = min(args.head_max_iter, 100)
        args.batch_size = min(args.batch_size, 64)
        if args.sigma is None:
            args.sigma = 1e-3
    else:
        if args.sigma is None:
            raise SystemExit("--sigma is required (calibrate the radius first)")
        args.sel_split = args.sel_split or "sel"
        args.val_split = args.val_split or "val"
        args.n_candidates = args.n_candidates or 512
    if args.n_candidates < 1:
        raise SystemExit("--n-candidates must be >= 1")

    # Fixed train subset: always the committed <=5,000 index file; --subset-size
    # only truncates it for dry-run/debug and is recorded in the run config.
    subset_indices, _ = ensure_train_subset(
        args.dataset, size=B3_SUBSET_SIZE
    )
    if args.subset_size is not None:
        subset_indices = subset_indices[: int(args.subset_size)]
    subset_sha = indices_sha256(subset_indices)
    file_payload = json.loads(subset_file(args.dataset).read_text(encoding="utf-8"))
    subset_file_sha = file_payload["content_sha256"]

    candidates = [(i, 1) for i in range(int(args.n_candidates))]
    config: dict = {
        "experiment": "psv-b3-refit-driver",
        "version": 1,
        "dry_run": dry,
        "model": args.model,
        "dataset": args.dataset,
        "geometry": B3_GEOMETRY,
        "sigma": float(args.sigma),
        "master_seed": int(args.master_seed),
        "sel_split": args.sel_split,
        "val_split": args.val_split,
        "train_subset_file": subset_file(args.dataset).name,
        "train_subset_file_sha256": subset_file_sha,
        "train_subset_size": int(len(subset_indices)),
        "train_subset_sha256": subset_sha,
        "n_candidates": int(args.n_candidates),
        "candidates": [list(c) for c in candidates],
        "batch_size": int(args.batch_size),
        "shard_size": int(args.shard_size),
        "head_max_iter": int(args.head_max_iter),
        "probe_max_iter": int(args.probe_max_iter),
        "bf16_autocast": bool(args.bf16),
        "precision_gate_passed": bool(args.precision_gate_passed),
    }
    record = build_run_record(
        config, allow_dirty=bool(dry or args.allow_dirty)
    )
    if record["git_dirty"] and not (dry or args.allow_dirty):
        raise SystemExit("refusing to run from a dirty tree")
    print(
        f"[run] config_hash={record['config_hash']} git={record['git_commit']} "
        f"dirty={record['git_dirty']} dry={dry}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = load_backbone(args.model, device=device)
    try:
        head = ensure_base_head(
            backbone, args.dataset, max_iter=int(args.probe_max_iter)
        )
        print(
            f"[head] {args.model}/{args.dataset}: l2={head['l2']:.3e} "
            f"val_acc={head['val_acc']:.4f} ||W||={head['weight_norm']:.3f} "
            f"cache={head['from_cache']}",
            flush=True,
        )
        evaluator = RefitEvaluator(
            backbone,
            args.dataset,
            float(args.sigma),
            int(args.master_seed),
            float(head["l2"]),
            head["W"],
            head["c"],
            subset_indices=subset_indices,
            subset_sha256=subset_sha,
            subset_file_sha256=subset_file_sha,
            geometry=B3_GEOMETRY,
            sel_split=args.sel_split,
            val_split=args.val_split,
            bf16=bool(args.bf16),
            precision_gate_passed=bool(args.precision_gate_passed),
            batch_size=int(args.batch_size),
            shard_size=int(args.shard_size),
            head_max_iter=int(args.head_max_iter),
        )
        print(
            f"[ref] base={json.dumps(evaluator.base_metrics, sort_keys=True)} "
            f"b0_refit={json.dumps(evaluator.b0_metrics, sort_keys=True)}",
            flush=True,
        )

        report = evaluator.run_pass1(
            candidates,
            overwrite=bool(args.overwrite),
            verbose=args.verbose,
        )
        print(
            f"[pass1] {report.n_candidates} candidates, {report.n_shards} shards, "
            f"computed={report.n_computed} skipped={report.n_skipped} "
            f"complete={report.complete} images={report.images_processed} "
            f"({report.elapsed_s:.1f}s)",
            flush=True,
        )
        shard = evaluator.load_pass1(candidates)
        order = rank_candidates(shard.rewards)
        top = [candidates[int(j)] for j in order[:50]]
        ks = _clamp_ks(len(candidates))
        print(
            "[select] top: "
            + ", ".join(
                f"({top[j][0]},{top[j][1]:+d})"
                f"[task={shard.rewards[order[j], 0]:.4f},ce={shard.rewards[order[j], 1]:.4f}]"
                for j in range(min(len(top), 5))
            ),
            flush=True,
        )

        payload: dict = {
            "run": record,
            "refit_config_hash": evaluator.config_hash,
            "run_dir": str(evaluator.run_dir),
            "base_metrics": evaluator.base_metrics,
            "b0_refit": {
                "l2": evaluator.b0.l2,
                "train_acc": evaluator.b0.train_acc,
                "weight_norm": evaluator.b0.weight_norm,
                "metrics": evaluator.b0_metrics,
            },
            "pass1": {
                "n_candidates": report.n_candidates,
                "n_shards": report.n_shards,
                "complete": report.complete,
                "elapsed_s": report.elapsed_s,
                "images_processed": report.images_processed,
            },
            "ks": list(ks),
            "selection": [
                {
                    "rank": j,
                    "index": int(top[j][0]),
                    "sign": int(top[j][1]),
                    "sel_task": float(shard.rewards[order[j], 0]),
                    "sel_ce": float(shard.rewards[order[j], 1]),
                    "val_task": float(shard.rewards[order[j], 2]),
                    "val_ce": float(shard.rewards[order[j], 3]),
                    "head_train_acc": float(shard.head_stats[order[j], 0]),
                    "head_weight_norm": float(shard.head_stats[order[j], 1]),
                    "sel_flip_vs_base": float(shard.head_stats[order[j], 2]),
                }
                for j in range(min(len(top), 50))
            ],
        }

        if dry:
            # Dry-run must not touch guarded test splits.
            payload["pass2"] = "skipped_dry_run"
            print(
                f"[dry] N={len(candidates)} subset={len(subset_indices)} "
                f"sel={args.sel_split} val={args.val_split}; no test access",
                flush=True,
            )
        else:
            frozen_hash = evaluator.config_hash
            members = top[:50]
            member_W = shard.heads_W[order[: len(members)]]
            member_c = shard.heads_c[order[: len(members)]]
            splits = ("test",) if args.dataset == "waterbirds" else ("id_test", "test")
            pass2 = evaluator.run_pass2(
                members,
                member_W,
                member_c,
                splits,
                frozen_config_hash=frozen_hash,
                overwrite=bool(args.overwrite),
                verbose=args.verbose,
            )
            metrics = _test_metrics(pass2, evaluator, members, ks, frozen_hash)
            payload["pass2"] = {
                "pass2_hash": pass2.pass2_hash,
                "members": [list(m) for m in members],
                "splits": list(splits),
                "images_processed": pass2.images_processed,
                "elapsed_s": pass2.elapsed_s,
                "metrics": metrics,
            }
            print(
                f"[pass2] {len(members)} members, splits={splits}, "
                f"images={pass2.images_processed} ({pass2.elapsed_s:.1f}s)",
                flush=True,
            )
            for split in splits:
                table = metrics[split]
                base = table["base"]["vote_task"]
                b0 = table["b0_refit"]["vote_task"]
                line = f"[test] {split}: base={base:.4f} b0_refit={b0:.4f} "
                line += " ".join(
                    f"K{k}={table['ks'][str(k)]['vote_task']:.4f}" for k in ks
                )
                print(line, flush=True)

        out_path = evaluator.run_dir / "b3_summary.json"
        out_path.write_text(
            json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"[out] {out_path}", flush=True)

        peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        if peak > GPU_BUDGET_GB:
            raise RuntimeError(f"peak GPU memory {peak:.1f} GB > {GPU_BUDGET_GB} GB")

        if not dry:
            append_result(
                {
                    "kind": "b3_refit",
                    "timestamp": time.strftime("%FT%T%z"),
                    "config_hash": record["config_hash"],
                    "refit_config_hash": evaluator.config_hash,
                    "git_commit": record["git_commit"],
                    "git_dirty": record["git_dirty"],
                    "versions": record["versions"],
                    "model": args.model,
                    "dataset": args.dataset,
                    "sigma": float(args.sigma),
                    "master_seed": int(args.master_seed),
                    "n_candidates": int(args.n_candidates),
                    "base_metrics": evaluator.base_metrics,
                    "b0_refit_metrics": evaluator.b0_metrics,
                    "pass1": payload["pass1"],
                    "pass2": payload["pass2"],
                    "peak_memory_gb": peak,
                    "artifact": str(out_path),
                }
            )
    finally:
        del backbone
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
