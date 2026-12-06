# Environment snapshot — Phase 0 step 1 (2026-12-03)
Machine-readable: `experiments/env/env.json` (written by `scripts/phase0/env_report.py`; all values read live).

## Compute
- GPUs: 8 × NVIDIA RTX A6000, 46,068 MiB each; driver 580.178.04.
- CUDA sanity: fp32 1024×1024 matmul finite on **GPU 4** (`CUDA_VISIBLE_DEVICES=4`; snapshot 0 % util, 4 MiB used). Only GPU use in this step.
- Shared machine: at snapshot GPUs 0/2/3 (~7.6 GB each) and 6 (~36.6 GB) were occupied by other users.

## Software (venv, uv 0.13.12, `uv.lock` sha256 `71344e30dd7f…e58c`)
- Python 3.12.3 (`requires-python >=3.12,<3.13`).
- torch 2.14.1+cu126 (CUDA runtime 12.6, cuDNN 9.10.2); torchvision 0.29.1+cu126.
- transformers 5.25.1 · timm 1.0.31 · open_clip 4.2.2 · wilds 2.0.1 · huggingface_hub 2.5.0 · safetensors 0.8.0.
- numpy 2.5.5 · scipy 1.18.1 · scikit-learn 1.9.1 · pandas 3.1.2 · pyarrow 26.0.1 · matplotlib 3.11.2.

## Host
- OS Ubuntu 24.04.4 LTS, kernel 6.8.0-138-generic. CPU AMD EPYC 73F3 16-Core (64 threads). RAM 236 GB.
- Disk `/` (root): 943 GB total, **35–37 GB free (96 % used)** — nothing may be written here.
- Disk `/data`: 15,241 GB total, ~7.6–8.3 TB free. Project area `/data/hadar/radnopt-ssl` = 60 GB (data 52, uv-cache 6.9, hf 0.76, venv 0.12).

## Paths — must be exported on EVERY `uv run` (they are NOT set globally)
- `UV_PROJECT_ENVIRONMENT=/data/hadar/radnopt-ssl/venv`, `UV_CACHE_DIR=/data/hadar/radnopt-ssl/uv-cache`, `HF_HOME=/data/hadar/radnopt-ssl/hf`.
- Data root: `/data/hadar/radnopt-ssl/data`.
- Without them uv silently creates `<repo>/.venv` and `~/.cache/uv` on the nearly-full root FS (observed twice during this step: 2.5 GB and 6.8 GB; both removed). **Use `scripts/phase0/run.sh`**, which sets them.

## Code
- git HEAD `09ac41753f8ad1cd7765690563f86cc911579822` (branch main). `git_dirty=true` only because no commit exists yet: `pyproject.toml`, `uv.lock`, `scripts/` and all project files are untracked.

## Known incompatibility (needs a decision before the experiment data loader is written)
- wilds 2.0.1 FMoW loader × pandas 3.1.2: `pd.to_datetime(metadata['timestamp'])` (`fmow_dataset.py` L102) raises `ValueError` on the mixed-precision ISO timestamps (`…T02:48:56.643Z`). Waterbirds is unaffected. The Phase-0 verification used a `format='ISO8601'` fallback inside `scripts/phase0/ds_info.py` only (parsing is identical; no data changed). Options: pin `pandas<3` in `pyproject.toml`, or apply the same fallback in the project loader.

## Reproduce
```
cd /home/hadar/projects/radnopt-ssl/N7-A02-study
scripts/phase0/run.sh -c "import torch; print(torch.__version__)"        # any script, CPU only
CUDA_VISIBLE_DEVICES=<idle idx> scripts/phase0/run.sh scripts/phase0/env_report.py   # rewrites env.json (tiny matmul)
```
