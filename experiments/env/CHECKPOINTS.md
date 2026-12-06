# Backbone checkpoints — Phase 0 step 1 (2026-12-03)
Machine-readable: `experiments/env/checkpoints.json` (sources: HF Hub API `check_ckpts.py`, local pilot weights `pilot_ckpts.py`,
installed timm/open_clip resolution `build_checkpoints.py`). HF_TOKEN unset. Params = HF `safetensors.total` unless noted.

## Every identifier in SPEC §8.1

| Role (SPEC) | Identifier | Resolves | Commit sha | License (card) | Params | Gated |
|---|---|---|---|---|---|---|
| DINOv2 ViT-S/14 (Phase 3) | `facebook/dinov2-small` | yes | `ed25f3a31f` | apache-2.0 | 22,056,576 | no |
| DINOv2 ViT-B/14 (**pilot**) | `facebook/dinov2-base` | yes | `f9e44c814b` | apache-2.0 | 86,580,480 | no |
| DINOv2 ViT-L/14 (Phase 3) | `facebook/dinov2-large` | yes | `47b73eefe9` | apache-2.0 | 304,368,640 | no |
| DINOv2 ViT-g/14 (Phase 3) | `facebook/dinov2-giant` | yes | `611a9d42f2` | apache-2.0 | 1,136,480,768 | no |
| MAE ViT-B/16 (**pilot**) | `facebook/vit-mae-base` | yes | `25b184bea5` | apache-2.0 | 111,907,840 (incl. decoder; encoder 85,798,656) | no |
| MAE ViT-B/16 (pilot alt) | timm `vit_base_patch16_224.mae` → `timm/vit_base_patch16_224.mae` | yes | `a64dffd137` | cc-by-nc-4.0 | 85,798,656 | no |
| MAE ViT-L/16 (Phase 3) | `facebook/vit-mae-large` | yes | `142cb8c25e` | apache-2.0 | n/a (`.bin` only, 1,318,371,301 B) | no |
| MAE ViT-L/16 (Phase 3 alt) | timm `vit_large_patch16_224.mae` → `timm/vit_large_patch16_224.mae` | yes | `126727e9b8` | cc-by-nc-4.0 | 303,301,632 | no |
| MAE ViT-H/14 (Phase 3) | `facebook/vit-mae-huge` | yes | `fb81d96af9` | apache-2.0 | n/a (`.bin` only, 2,628,551,461 B) | no |
| MAE ViT-H/14 (Phase 3 alt) | timm `vit_huge_patch14_224.mae` → `timm/vit_huge_patch14_224.mae` | yes | `4d45315706` | cc-by-nc-4.0 | 630,764,800 | no |
| CLIP ViT-B/16 image tower (Phase 3) | open_clip tag `('ViT-B-16','openai')` → `timm/vit_base_patch16_clip_224.openai` | yes | `977e3dd0ec` | apache-2.0 | 85,799,424 (timm, encoder only) | no |
| CLIP ViT-B/16 alt | open_clip `('ViT-B-16','laion2b_s34b_b88k')` → `laion/CLIP-ViT-B-16-laion2B-s34B-b88K` | yes | `7288da5a0d` | mit | n/a | no |
| I-JEPA ViT-H/14 (optional) | `facebook/ijepa_vith14_1k` | yes | `f157467ea5` | cc-by-nc-4.0 | 630,762,240 | no |
| DINOv3 ViT-7B (optional) | `facebook/dinov3-vit7b16-pretrain-lvd1689m` | yes (metadata) | `b803677537` | other → `dinov3-license` | 6,716,035,072 | **manual** |

All 21 probed repos resolve; none of the SPEC ids is wrong or nonexistent. Embedding dims (timm, CPU): MAE-B 768, MAE-L 1024, MAE-H 1280, CLIP-B/16 768.

## Flags / open choices (no silent substitution)
1. **DINOv3 ViT-7B is gated (`manual`).** SPEC gives no id; two exist — `…-pretrain-lvd1689m` (natural images; suggested) and `…-pretrain-sat493m` (satellite). Even `config.json` returns `GatedRepoError 401` without a token → needs an HF account, acceptance of the DINOv3 License, manual approval and `HF_TOKEN`. Cannot be verified further now.
2. **MAE ViT-L/16 and ViT-H/14: SPEC gives no id.** Two sources exist (table). License conflict: the `facebook/vit-mae-*` cards say apache-2.0, while timm's config tags the same upstream MAE weights (`dl.fbaipublicfiles.com/mae/pretrain/…`) **cc-by-nc-4.0**. Treat MAE as non-commercial unless the PI decides otherwise.
3. **CLIP tag: SPEC gives none.** open_clip 4.2.2 lists 14 `ViT-B-16*` tags; suggested canonical: `('ViT-B-16','openai')` (OpenAI CLIP ViT-B/16, quick_gelu). The two pilot alternatives in the table are both ungated.
4. **Model cards give no linear-probe recipe.** Both HF cards only say "linear layer on top of the encoder"; preprocessing below is from `preprocessor_config.json` and the upstream repos (labelled).

## Pilot models (downloaded under HF_HOME, hashed locally, CPU forward, fp32, eval, `torch.manual_seed(0)`, input `[2,3,224,224]`)
**`facebook/dinov2-base`** @ `f9e44c814b77203eaa57a6bdbbd535f21ede1415`
- Weight: `model.safetensors` 346,345,912 B, sha256 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` (equals HF LFS sha256).
- Smoke: `last_hidden_state` `[2,257,768]` (1 CLS + 16×16 patches, patch 14), `pooler_output` `[2,768]`, **CLS dim 768**, finite.
- Card: "One typically places a linear layer on top of the [CLS] token". Config: 12 layers, 12 heads, hidden 768, `image_size` 518.
- Preprocessor (`BitImageProcessor`): resize shortest edge **256** (bicubic) → **center crop 224×224** → ×1/255 → mean **[0.485, 0.456, 0.406]**, std **[0.229, 0.224, 0.225]**, RGB. Upstream repo ships ImageNet 1-/4-layer linear heads (`dinov2_vitb14_linear_head.pth`).

**`facebook/vit-mae-base`** @ `25b184bea5538bf5c4c852c79d221195fdd2778d`
- Weight: `model.safetensors` 447,670,680 B, sha256 `479dcef4bd5df06259399027b789f21e9d9a1b79f37155a64176d55bc26fdae8` (equals HF LFS sha256).
- Smoke (`ViTMAEModel`, `mask_ratio=0`): `last_hidden_state` `[2,197,768]`, `pooler_output` None → CLS = `last_hidden_state[:,0]`, **CLS dim 768**, finite. Config: patch 16, 12 layers, 12 heads, hidden 768, `image_size` 224, `mask_ratio` 0.75 (decoder 8×512 is in the checkpoint).
- Card: "train a standard classifier by placing a linear layer on top of the pre-trained encoder" (token unspecified).
- Preprocessor (`ViTMAEImageProcessor`): resize **directly to 224×224** (bilinear, no crop) → ×1/255 → mean **[0.485, 0.456, 0.406]**, std **[0.229, 0.224, 0.225]**.
- Upstream `main_linprobe.py` (supplementary): probes the **CLS token** by default; val = Resize 256 (bicubic) → CenterCrop 224 → ImageNet normalize. This differs from the HF preprocessor (bilinear, no crop) — SPEC must pick one.

## Reproduce
```
scripts/phase0/run.sh scripts/phase0/check_ckpts.py      # HF API metadata only
scripts/phase0/run.sh scripts/phase0/pilot_ckpts.py      # downloads 2 pilot weights (~0.8 GB) into HF_HOME
scripts/phase0/run.sh scripts/phase0/build_checkpoints.py
```
