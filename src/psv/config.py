"""Run configuration hashing, git state, and version capture (SPEC §9.6).

A run config is a JSON/YAML-compatible mapping.  Its identity is the sha256 of
a canonical JSON encoding (sorted keys, compact separators), so key order in
the source file does not matter while any value change does.  Non-test runs
must come from a clean git tree (``require_clean`` / ``build_run_record``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Distribution names whose versions are recorded with every run.
RECORDED_LIBRARIES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "pyarrow",
    "torch",
    "torchvision",
    "transformers",
    "timm",
    "open_clip_torch",
    "wilds",
    "matplotlib",
)


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"config value of type {type(value).__name__} is not JSON-serialisable")


def canonical_json(config: Mapping[str, Any]) -> str:
    """Canonical JSON encoding: sorted keys, no whitespace, NaN rejected."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    return json.dumps(
        dict(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=_json_default,
    )


def config_hash(config: Mapping[str, Any]) -> str:
    """Lowercase 64-char sha256 of :func:`canonical_json` (a config hash)."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load one YAML run config (must be a mapping)."""
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise TypeError(f"{path}: expected a YAML mapping, got {type(loaded).__name__}")
    return loaded


def _run_git(args: list[str], repo_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )


def git_commit(repo_dir: str | Path | None = None) -> str | None:
    """Current commit hash, or ``None`` if ``repo_dir`` is not a git repo."""
    repo = Path(repo_dir) if repo_dir is not None else PROJECT_ROOT
    result = _run_git(["rev-parse", "HEAD"], repo)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def git_is_dirty(repo_dir: str | Path | None = None) -> bool:
    """True if the work tree has any modified, staged or untracked file."""
    repo = Path(repo_dir) if repo_dir is not None else PROJECT_ROOT
    result = _run_git(["status", "--porcelain"], repo)
    if result.returncode != 0:
        return True  # not a git repo: cannot certify cleanliness
    return bool(result.stdout.strip())


def git_state(repo_dir: str | Path | None = None) -> tuple[str | None, bool]:
    """Return ``(commit, dirty)`` for ``repo_dir``."""
    return git_commit(repo_dir), git_is_dirty(repo_dir)


def require_clean(
    allow_dirty: bool = False, repo_dir: str | Path | None = None
) -> tuple[str | None, bool]:
    """Refuse a dirty/unversioned tree unless ``allow_dirty`` (tests only)."""
    commit, dirty = git_state(repo_dir)
    if dirty and not allow_dirty:
        raise RuntimeError(
            "refusing to run from a dirty or unversioned tree "
            f"(repo={repo_dir or PROJECT_ROOT}, commit={commit}); "
            "commit the code or pass allow_dirty=True for tests only"
        )
    return commit, dirty


def _driver_version() -> str | None:
    """Best-effort NVIDIA driver version; never raises."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if result.returncode == 0:
            versions = {line.strip() for line in result.stdout.splitlines() if line.strip()}
            return ",".join(sorted(versions)) or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def runtime_versions(*, include_gpu: bool = True) -> dict[str, Any]:
    """Record interpreter, library, CUDA/cuDNN and (optionally) GPU versions."""
    libraries: dict[str, str | None] = {}
    for name in RECORDED_LIBRARIES:
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libraries[name] = None

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": libraries,
        "cuda": None,
        "cudnn": None,
        "gpu": None,
        "driver": None,
    }

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return info

    info["cuda"] = torch.version.cuda
    try:
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception:  # pragma: no cover - defensive
        info["cudnn"] = None
    if include_gpu and torch.cuda.is_available():
        info["gpu"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_gb": round(
                    torch.cuda.get_device_properties(i).total_memory / 1024**3, 3
                ),
            }
            for i in range(torch.cuda.device_count())
        ]
        info["driver"] = _driver_version()
    return info


def build_run_record(
    config: Mapping[str, Any],
    *,
    repo_dir: str | Path | None = None,
    allow_dirty: bool = False,
    include_gpu: bool = True,
) -> dict[str, Any]:
    """Provenance record to store with every output artifact.

    Refuses a dirty tree unless ``allow_dirty``; includes the config, its
    canonical hash, git commit/dirty flag, and runtime versions.
    """
    commit, dirty = require_clean(allow_dirty=allow_dirty, repo_dir=repo_dir)
    return {
        "config": dict(config),
        "config_hash": config_hash(config),
        "git_commit": commit,
        "git_dirty": dirty,
        "versions": runtime_versions(include_gpu=include_gpu),
    }
