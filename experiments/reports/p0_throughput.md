# P0 throughput (SPEC §9.5) — measured under contention

config `d13bfdc027d0506df75d417ad9ab0933e6b48329265915211022097565fc5484` · commit `089ceab6d924a4aef267392cf005d8d41bb4fc0f` · dirty=False · peak 3.50 GB · duty target 0.90.

Other users' GPU 4 nvidia-smi util: start 100% → end 100% (memory used 27536 → 27915 MB of 46068 MB).

Images/s: apply θ_i + restore + forward, best batch of 64, 128, 256; median of 3 repeats.

| model | path | geometry | dtype | batch | img/s | spread |
|---|---|---|---|---|---|---|
| dinov2-base | full | Giso | fp32 | 64 | 277.6 | 0.5% |
| dinov2-base | full | Giso | bf16 | 128 | 429.0 | 128.1% |
| dinov2-base | cached | Glast | fp32 | 64 | 747.7 | 5.2% |
| dinov2-base | cached | Glast | bf16 | 128 | 1108.9 | 0.9% |
| vit-mae-base | full | Giso | fp32 | 128 | 371.5 | 0.4% |
| vit-mae-base | full | Giso | bf16 | 256 | 1249.7 | 0.1% |
| vit-mae-base | cached | Glast | fp32 | 64 | 1237.6 | 6.3% |
| vit-mae-base | cached | Glast | bf16 | 128 | 1401.6 | 5.5% |

All numbers are effective rates under the 0.90 duty-cycle and shared-GPU contention; use them for planning, not as peak hardware rates.

Artifact: /data/hadar/radnopt-ssl/p0/throughput_d13bfdc027d0.json
