# RESULTS.md — dated running log (spec v1.1)

## 2026-12-03 — Phase 0 start (machine record pending worker report)
- Snapshot at start: 8x NVIDIA RTX A6000 (46 GB), driver 580.178.04, CUDA 13.0 (driver), Python 3.12.3, 64 CPU, 220 GB RAM.
- Shared machine: GPUs 0,2,3,6 in use by another user; 1,4,5,7 idle at snapshot. Policy in DECISIONS.md.
- Root FS 36 GB free; data/caches on /data/hadar/radnopt-ssl.
- Sub-agents: OpenCode only (user directive).

## 2026-12-03 — Phase 0 step 1: environment, checkpoint ids, dataset sizes (preliminary; G0 NOT yet evaluated)
Evidence: experiments/env/{ENV,CHECKPOINTS,DATASETS}.md (worker opencode-go/glm-5.4, pre-routing-table model). Repo HEAD 09ac417 (no code commits yet; config hashes n/a).
- Env: 8x RTX A6000 46 GB, driver 580.178.04, torch 2.14.1+cu126, transformers 5.25.1, timm 1.0.31, open_clip 4.2.2, wilds 2.0.1, py3.12.3.
- Checkpoints: all 21 probed ids resolve. Pilot sha256 recorded (DINOv2-B d73036b5…, MAE-B 479dcef4…; match HF LFS). CLS dim 768 both.
- Waterbirds (official loader): train 4,795 / val 1,199 / test 5,794; 2 classes; smallest train group 56 -> proportional 1,000-sel gets ~12 (flag for H7/power).
- FMoW v1.1: train 76,863 / id_val 11,483 / id_test 11,327 / val(OOD) 19,915 / test(OOD) 22,108; 62 classes, 6 regions.
- Camelyon17 v1.0 reachable (not downloaded). No local ImageNet*.
- Anomalies: wilds FMoW loader x pandas 3 crash; worker twice wrote ~6.8 GB to root FS by running uv without env vars (cleaned; scripts/phase0/run.sh now sets them).

## 2026-12-05 — Phase 0 progress / anomaly: §9.7 m_eff^c unit test cannot pass as written
- WP1 (data, splits, caches): 12 tests pass; caches built (Waterbirds 11,788 imgs; FMoW 141,696; 0 missing). sel counts — Waterbirds groups (lbl, wbl, lbw, wbw) 730/12/38/220; FMoW regions Asia 1158, Europe 2265, Americas 1364, Africa 103, Oceania 107, Other 3 (official worst-region skips Other).
- WP2 (metrics/stats/config/linmodel/diagnostics): 52/53 tests pass. One real bug found and fixed (exact_logit_changes axis). Prop.1 sim/pred 0.981 (m=100), 1.005 (m=1000): PASS. m_eff^c/analytic at N=1000: 0.915 (m=100), 0.496 (m=1000): the strict §9.7 check fails; diagnosis = finite-N bias m/(1+m/N). Resolved by SPEC Amendment A1 (dated 2026-12-05, before freeze). Raw numbers were seen before the amendment was written.
- FMoW loader needs ISO8601 timestamp fallback (wrapped in data.py; split sizes unchanged).
- WP3a (backbone/probe/perturb): code + tests written; extraction of DINOv2-B features partial (Waterbirds train/val only) — worker session ended early; re-launched.

## 2026-12-11 — Phase 0 status snapshot (G0 NOT yet decided; no Phase 1 experiment has run)
Commit 324785f. Tests: 161 pass (GPU tests included; `scripts/run.sh -m pytest`). Reviews: two rounds (r1, r2) in experiments/reviews/; r2 item #2 (selection-rule ranking) implemented in WP5a `select.py`; r2 #7/#8 accepted as limitations.
- **LP sanity (G0 criterion):** ours vs sklearn within 0.05 pt on val and test in all four cells (experiments/reports/p0_lp.md; DINOv2-B Waterbirds test 94.94 / worst-group 84.11; FMoW id_test 45.65). Published LP reference numbers: [NEEDS INPUT] (none verified).
- **Precision gate (bf16 vs fp32 Δz, 64 candidates):**
  - DINOv2-B Waterbirds: Giso cos 0.9926 (pass), Grel cos 0.9948 (pass), calibrated at 0.5% flip (from gate log; JSON artifact /data/hadar/radnopt-ssl/p0/, not in repo).
  - DINOv2-B FMoW Giso: cos 0.334 (FAIL) → all FMoW PSV forwards fp32.
  - MAE-B Waterbirds (experiments/reports/p0_precision_mae.md): 0.5% flip radius **unreachable** (probe predicts ~one class; flip 0 up to σ=1). Fixed-σ fallback (DINOv2-B values, NOT calibrated): Giso σ=4e-4 cos 0.863 (FAIL), Grel σ=0.0224 cos 0.998 (pass). Deviation from §9.3 recorded here. MAE-B FMoW precision not yet run (FMoW is fp32 anyway).
  - Consequence: fp32 for FMoW and MAE-B Giso; bf16 only where passed (DINOv2-B Waterbirds). 
- **Throughput / cost** (measured under contention from another user; experiments/reports/p0_throughput.md, p0_cost.md, commit a99ddcc, cost cfg c37b846d0a55): Phase 1 (B3+calibration, 4 cells × 3 seeds) ≈ 44 (bf16) – 89 (fp32) GPU-h; Phase 2 at full inventory ≈ 387–739 GPU-h at R=1, i.e. needs the staged plan of DECISIONS.md/Amendment A2; several single runs (FMoW full-weight, N=1024) exceed 12 GPU-h in fp32.
- **Anomalies:** (1) §9.7 m_eff^c unit test infeasible as written → Amendment A1. (2) MAE-B × Waterbirds probe degenerate (val 77.8%, worst-group 0%, L2 at grid edge) → likely uninformative cell; open scientific issue. (3) First MAE-B gate run errored (fallback caught wrong exception type, bug in brief); that errored report was discarded (not evidence). (4) All 8 GPUs shared with another user; throughput numbers are contended.
- **Gate decision:** pending PI/user review — remaining items: write final G0 decision with staged-compute plan; no experiment launched yet.

## 2026-12-14 — GATE G0 DECISION: PASS (with precision policy and staged compute)
Commit at decision: a135fb9 (code identical to 324785f; later commits docs/routing only). Evidence: 2026-12-11 snapshot above.
- Criteria: (1) all tests pass — 161/161 ✔. (2) precision gate — adopted-fp32 branch where bf16 fails, cost re-projected in p0_cost.md (both columns) ✔. (3) LP within 2 pts of sklearn — max gap 0.05 pt ✔. (4) projected cost vs caps — full Phase 2 inventory exceeds even the A2-raised caps, so branch = staged plan (DECISIONS.md): Waterbirds first; FMoW on Glast first; full-weight FMoW only if Waterbirds/Glast shows signal; seeds 1–2 only at the val-chosen radius. Each stage re-projected before launch; stop and ask if a run is projected over caps. No single Phase 1 run on Waterbirds exceeds 12 GPU-h (B3 fp32 ≤ 4 h).
- **Precision policy:** bf16 allowed ONLY for DINOv2-B × Waterbirds (Giso, Grel pass). fp32 for all FMoW and for MAE-B Giso. MAE-B FMoW unmeasured → fp32 until measured.
- **Deviation recorded:** MAE-B × Waterbirds precision used uncalibrated fixed-σ fallback; that cell's probe is degenerate (worst-group 0%) and is flagged as likely uninformative; it is excluded from Phase 1 launch until the probe issue is decided (reported at G1).
- Anomalies: see snapshot. Next: Phase 1, Waterbirds × DINOv2-B first (radius calibration, then B-arms).
