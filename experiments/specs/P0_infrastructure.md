# Spec P0 — Infrastructure (SPEC.md §9, §10 Phase 0, Gate G0)

Source of truth: `SPEC.md` v1.1. This file only operationalises Phase 0; it changes no hypothesis, metric, gate or reward. Anything ambiguous → worker reports, does not decide.

## Question / decision informed
Can we run PSV experiments correctly and within the compute cap? Informs G0 → permission to start Phase 1. No scientific hypothesis is tested in Phase 0.

## Claim supported
None. Correctness of machinery only (b*, vote, worst-group metric, m_eff^c estimator, deterministic noise, apply/restore, precision).

## Data / splits / preprocessing
- Evidence: `experiments/env/*.md`. Data root `/data/hadar/radnopt-ssl/data`; all caches/outputs under `/data/hadar/radnopt-ssl/` (root FS has ~35 GB free — never write large files there; always run via `scripts/phase0/run.sh` which sets UV/HF vars).
- Preprocessing (all backbones, DECISIONS 2026-12-03): resize 256 bicubic → center-crop 224 → ImageNet mean/std. Decode each image once to a uint8 224×224×3 memmap per dataset/split (`/data/hadar/radnopt-ssl/cache/<dataset>/<split>.u8`), so evaluation is GPU-bound, not decode-bound. No train-time augmentation. R2 (TTA) is Phase 2, not built now.
- Splits (seed 0, index files committed under `splits/`, identical for all arms; WILDS split keys):
  - Waterbirds: official train / val / test. `sel` = stratified-by-group 1,000 drawn from official train; `train` = official train minus `sel`; nested `sel` subsets {50,200,1000,all-of-sel} for H7. ID test = `test` avg acc; OOD = worst of 4 groups on `test`.
  - FMoW: `sel` = 5,000 from official train stratified by region×class where possible (fallback: region, then class; record which); `train` = train minus `sel`; `val` = `id_val`; ID test = `id_test`; OOD test = `test`, worst-region accuracy. Loader `val` (OOD val) is unused.
  - Every split file stores indices + sha256; a test asserts disjointness of train/sel and that test is never read by the LP/selection code paths (test accessed only through a function that requires a `frozen_config_hash` argument).
- pandas<3 pin (wilds FMoW loader bug).

## Components (package `src/psv/`, one module each; keep small)
1. `data.py` — loaders, splits, uint8 cache, batch iterator.
2. `backbone.py` — load DINOv2-B / MAE-B (HF), CLS after final norm (MAE: HF `ViTMAEModel` without masking, `mask_ratio=0`; record that choice), fp32 master copy θ0.
3. `probe.py` — Stage 1 LP (§6.1): multinomial LR, full-batch GPU L-BFGS in fp32, L2 over 10 log-spaced values in [1e-6,1] chosen on `val`, record ‖W‖_F. Cache θ0 features.
4. `perturb.py` — deterministic ε_i from (master_seed, i, tensor_name) via a per-tensor `torch.Generator` seeded by a stable hash (sha256, not Python `hash`); apply = write θ0+σS⊙ε_i from the fp32 master into working weights (no add-then-subtract); restore = copy from master; geometries Giso, Grel, Gmn, Glast, Gfirst (§6.3); ε never stored.
5. `evaluate.py` — two-pass evaluator (§9.4): pass 1 scores N candidates on `sel` and `val`, stores `sel` logits (fp16) + rewards; pass 2 computes test logits for the union of top-50 under every registered rule + base. Resumable per candidate; writes NPZ/Parquet keyed by config hash.
6. `metrics.py` — b*(z) (§4, 1e-6 inside logs), plurality vote (ties → highest mean logit), logit averaging, worst-group/region accuracy, CE, flip rate.
7. `diagnostics.py` — decomposition (p_i, r_i, prior-energy fraction), **m_eff^c exactly as §4** (A, g centered per logit coordinate, `‖A‖_F²·‖Ag‖²/‖Aᵀ(Ag)‖²`, bootstrap median over 5 candidate resamples), `torch.func.jvp` linearization agreement, selection-noise null (σ_n², split-half σ_s², λ²), CKA/feature drift (can be stubbed with tests until Phase 2).
8. `stats.py` — paired stratified bootstrap (2,000 resamples; worst-group recomputed inside each resample).
9. `config.py` — one YAML per run, canonical-JSON sha256 hash, git commit + dirty flag, GPU/driver/CUDA/library versions recorded into every output; refuse to run on dirty tree for non-test runs.
10. `linmodel.py` — two-layer linear model of §2 (numpy/torch).

Calibration (radius bisect to target flip rate, §6.4) and arm drivers B0–B3, M1–M3, R1 are **Phase 1/2**, not Phase 0, except: radius-calibration function skeleton is allowed if tests need it.

## Tests (pytest; all blocking)
- b*: hand-computed 3-class example; extreme counts (zero predicted class) stays finite.
- vote: plurality, tie → highest mean logit, K=1 equals argmax.
- worst-group metric: known per-group accuracies; recomputed inside bootstrap.
- split stratification: group/region proportions within ±1 example; disjointness; reproducible from seed 0; test untouched.
- noise determinism: regenerate ε_i for same (seed,i,tensor) → bitwise equal across processes; different i/tensor → different; independent of call order.
- apply/restore: after restore all params bitwise equal to θ0 (state_dict compare), including after 100 random applies.
- m_eff^c estimator: unit test on exact linear logit changes (two-layer linear model, isotropic Σ, m∈{100,1000}, N=1000 and N≥512): recovers analytic m_eff (Prop. 1, `tr(Σ)δᵀΣδ/‖Σδ‖²`) within 10%.
- Prop. 1 best-of-N MC: reproduce sim/pred ratio within 0.87–1.37 wherever pred<0.3 (spec §9.7). If this fails, report — do not tune the test to pass.
- Config hash stable across key order; changes when any value changes.

## Gates inside G0
1. **Precision gate (blocking, §9.3):** 64 candidates, Giso at the 0.5%-flip radius (calibrate minimally on the probe seeds), Δz fp32 (TF32 off, `torch.backends.cuda.matmul.allow_tf32=False`, cudnn tf32 off) vs bf16 autocast, on a `sel` subset; pass = mean cosine ≥ 0.95, else all PSV forwards fp32. Report for both pilot backbones.
2. **LP sanity (§10 G0):** our LP within 2 points of sklearn `LogisticRegression` (same features, same L2 mapping, same split) on Waterbirds and FMoW for DINOv2-B and MAE-B (val and test report; selection of L2 on `val` only). Cite published LP numbers if they exist for the same backbone/task (cite only verified sources; else `[NEEDS INPUT]`).
3. **Throughput table (§9.5):** images/s for {DINOv2-B, MAE-B} × {Giso/Grel full-weight, Glast cached} × {bf16, fp32} at best batch size, on ONE idle GPU, GPU util ≤ 90% by us; 3 repeats, median. Cost table: GPU-h ≈ N·(n_sel+n_val)/throughput + test pass, for N=512/1024, FMoW (n_sel 5,000, n_val 11,483) and Waterbirds (1,000 / 1,199), per arm/geometry; projected Phase 0–2 total vs 150 GPU-h cap and per-run vs 12 GPU-h cap. If projected > cap: **stop and report, do not run**.
4. All tests pass.

## Resources
- GPU policy (DECISIONS): ≤2 GPUs, idle-at-launch only (check `nvidia-smi`; other user occupies several), keep ≥2 of 8 free; our util ≤ 90% (batch size/duty tuned). Phase 0 compute budget ≤ 10 GPU-h total.
- Workers: OpenCode only, table in `AGENT_ROUTING.md`. **No git commits by workers** — PI commits after review. Seeds explicit everywhere.

## Work packages (each a separate narrow worker task; sequential)
- WP1 `data.py`, splits + tests, uint8 caches (CPU only).
- WP2 `metrics.py`, `stats.py`, `config.py`, `linmodel.py`, `diagnostics.py` (pure functions) + tests (CPU only).
- WP3 `backbone.py`, `probe.py`, `perturb.py`, `evaluate.py` + tests (small GPU).
- WP4 precision gate, LP sanity, throughput + cost table (GPU).
Review (`mimo-v2.6-pro`, ≤2 rounds, `WORKFLOWS/experiment-review.md`) after WP3, before WP4 runs that need the GPU for long.

## Artifacts
`src/psv/`, `tests/`, `splits/*.json`, `configs/`, `experiments/results.jsonl` records for gate runs, `experiments/reports/p0_{precision,lp,throughput,cost}.md` (≤40 lines each), G0 entry in `RESULTS.md` (written by PI), commit + config hashes.

## Acceptance / failure / stop
- G0 pass: all tests pass; precision gate pass (or fp32 adopted and cost re-projected); LP within 2 pts of sklearn; projected Phase 0–2 ≤ 150 GPU-h and every planned run ≤ 12 GPU-h (else stop, report).
- Failure: LP gap > 2 pts, m_eff^c test fails (>10%), noise/restore not bitwise → fix before anything else.
- Stop if two consecutive worker failures on the same package → narrow task or ask user.
