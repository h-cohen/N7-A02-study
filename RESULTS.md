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
