"""Assemble experiments/env/checkpoints.json from ckpt_api.json + pilot_ckpts.json (re-run those first),
plus: extra HF card fields, gated-access test (no token), timm name resolution + param count (CPU),
open_clip tag -> HF repo resolution. No weight downloads here. Run with HF_HOME under /data."""
import json, os, datetime, timm, open_clip, torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError
api = HfApi()
ckpt = json.load(open("experiments/env/ckpt_api.json"))
pilot = json.load(open("experiments/env/pilot_ckpts.json"))

spec_roles = {
 "DINOv2 ViT-S/14 (Phase 3)": ["facebook/dinov2-small"],
 "DINOv2 ViT-B/14 (PILOT)": ["facebook/dinov2-base"],
 "DINOv2 ViT-L/14 (Phase 3)": ["facebook/dinov2-large"],
 "DINOv2 ViT-g/14 (Phase 3)": ["facebook/dinov2-giant"],
 "MAE ViT-B/16 (PILOT; spec: facebook/vit-mae-base OR timm vit_base_patch16_224.mae)": ["facebook/vit-mae-base", "timm/vit_base_patch16_224.mae"],
 "MAE ViT-L/16 (Phase 3; spec gives no id)": ["facebook/vit-mae-large", "timm/vit_large_patch16_224.mae"],
 "MAE ViT-H/14 (Phase 3; spec gives no id)": ["facebook/vit-mae-huge", "timm/vit_huge_patch14_224.mae"],
 "CLIP ViT-B/16 image tower (Phase 3; spec gives no tag)": ["timm/vit_base_patch16_clip_224.openai", "laion/CLIP-ViT-B-16-laion2B-s34B-b88K", "openai/clip-vit-base-patch16"],
 "I-JEPA ViT-H/14 (optional)": ["facebook/ijepa_vith14_1k"],
 "DINOv3 ViT-7B (optional; spec: verify id + gated)": ["facebook/dinov3-vit7b16-pretrain-lvd1689m", "facebook/dinov3-vit7b16-pretrain-sat493m"],
}
# --- extra HF fields + gated access test (metadata only + config.json fetch) ---
for rid, v in ckpt.items():
    if not v.get("resolves"):
        continue
    try:
        m = api.model_info(rid)
        cd = m.card_data.to_dict() if m.card_data else {}
        v.update(license_name=cd.get("license_name"), license_link=cd.get("license_link"), base_model=cd.get("base_model"),
                 downloads=getattr(m, "downloads", None), last_modified=str(m.last_modified)[:19], library=m.library_name)
        try:
            p = hf_hub_download(rid, "config.json")
            v["config_json_fetch_without_token"] = "ok"
            v["config_model_type"] = json.load(open(p)).get("model_type")
        except HfHubHTTPError as e:
            v["config_json_fetch_without_token"] = f"{type(e).__name__} {getattr(e.response, 'status_code', '')}".strip()
        except Exception as e:
            v["config_json_fetch_without_token"] = type(e).__name__
    except Exception as e:
        v["extra_error"] = type(e).__name__ + ": " + str(e)[:100]

# --- timm names: resolve through installed timm, count params on CPU (no weights) ---
timm_names = ["vit_base_patch16_224.mae", "vit_large_patch16_224.mae", "vit_huge_patch14_224.mae",
              "vit_base_patch16_clip_224.openai", "vit_base_patch16_clip_224.laion2b"]
tm = {}
for n in timm_names:
    r = dict(in_list_models=n in timm.list_models(pretrained=True))
    try:
        c = timm.get_pretrained_cfg(n)
        r.update(hf_hub_id=c.hf_hub_id, license=c.license, url=c.url or None, input_size=list(c.input_size) if c.input_size else None,
                 crop_pct=c.crop_pct, mean=list(c.mean), std=list(c.std), interpolation=c.interpolation)
        m = timm.create_model(n, pretrained=False, num_classes=0)
        r["param_count_encoder_num_classes0"] = sum(p.numel() for p in m.parameters())
        r["embed_dim"] = m.embed_dim; r["patch_size"] = list(m.patch_embed.patch_size); del m
    except Exception as e:
        r["error"] = type(e).__name__ + ": " + str(e)[:120]
    tm[n] = r

# --- open_clip tags -> HF repo ---
oc = {t: dict(hf_hub=open_clip.get_pretrained_cfg("ViT-B-16", t).get("hf_hub"),
              url=open_clip.get_pretrained_cfg("ViT-B-16", t).get("url") or None,
              quick_gelu=open_clip.get_pretrained_cfg("ViT-B-16", t).get("quick_gelu"))
      for t in ["openai", "laion2b_s34b_b88k", "datacomp_xl_s13b_b90k"]}

out = dict(generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           source=dict(ckpt_api="scripts/phase0/check_ckpts.py", pilot="scripts/phase0/pilot_ckpts.py"),
           hf_token_set=bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
           spec_roles=spec_roles, hf_repos=ckpt, timm_names=tm, open_clip_vit_b_16=oc,
           open_clip_model_config_vit_b_16=open_clip.get_model_config("ViT-B-16"), pilot=pilot)
json.dump(out, open("experiments/env/checkpoints.json", "w"), indent=1)
print("repos:", len(ckpt), "resolved:", sum(v.get("resolves") is True for v in ckpt.values()))
for rid, v in ckpt.items():
    print(f"{rid:48s} res={v.get('resolves')} gated={v.get('gated')} lic={v.get('license')}/{v.get('license_name')} params={v.get('params')} cfg={v.get('config_json_fetch_without_token')} type={v.get('config_model_type')}")
for n, r in tm.items():
    print(n, {k: r.get(k) for k in ("in_list_models", "hf_hub", "license", "param_count_encoder_num_classes0", "embed_dim", "input_size", "error")})
print("open_clip:", oc)
