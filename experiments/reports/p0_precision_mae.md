# P0 precision gate (SPEC §9.3)

config `0c4d77c4fbb79c9cdff87f44eb5993297474c0d2d0069d48e3ebfe27cf5f2dd9` · commit `324785fb0afe90017ca1d7ebe04df62b4cc15fb7` · dirty=False · peak 1.79 GB · gpu util other users start/end: 0% / 80%

Δz fp32 (TF32 off) vs bf16 autocast, 64 candidates at the 0.5% median flip radius; pass = mean cosine ≥ 0.95.

> ⚠ **2 group(s) used the fixed-sigma fallback.** The 0.5% flip radius was unreachable (CalibrationError), so a pre-registered fixed sigma was used instead.  These rows are **not calibrated** and are marked `fixed_fallback`.

| model | dataset | geom | σ | σ source | flip | cos mean | cos min | cos med | argmax agree | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| vit-mae-base | waterbirds | Giso | 4.000e-04 | **fixed_fallback** | n/a (fallback) | 0.86277 | 0.50772 | 0.87622 | 100.000% | False |
| vit-mae-base | waterbirds | Grel | 2.240e-02 | **fixed_fallback** | n/a (fallback) | 0.99818 | 0.98892 | 0.99862 | 100.000% | True |

Verdict: FAIL — adopt fp32 for all PSV forwards.

Fixed-sigma fallbacks (not calibrated):

- vit-mae-base/waterbirds/Giso: σ=0.0004 (CalibrationError: target median flip 0.005 not reached by sigma=1 (best=0.00000, geometry=Giso))
- vit-mae-base/waterbirds/Grel: σ=0.0224 (CalibrationError: target median flip 0.005 not reached by sigma=1 (best=0.00000, geometry=Grel))

Artifacts: /data/hadar/radnopt-ssl/p0/precision_0c4d77c4fbb7.json
