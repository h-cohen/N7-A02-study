"""Resolve backbone ids via HF API (no weight download). Writes experiments/env/ckpt_api.json."""
import json, sys
from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError
api = HfApi()
ids = ["facebook/dinov2-small","facebook/dinov2-base","facebook/dinov2-large","facebook/dinov2-giant",
 "facebook/vit-mae-base","facebook/vit-mae-large","facebook/vit-mae-huge",
 "timm/vit_base_patch16_224.mae","timm/vit_large_patch16_224.mae","timm/vit_huge_patch14_224.mae",
 "facebook/ijepa_vith14_1k","facebook/ijepa_vith14_22k","facebook/ijepa_vith16_1k","facebook/ijepa_vitg16_22k",
 "facebook/dinov3-vit7b16-pretrain-lvd1689m","facebook/dinov3-vit7b16-pretrain-sat493m",
 "timm/vit_base_patch16_clip_224.openai","timm/vit_base_patch16_clip_224.laion2b","timm/vit_base_patch16_clip_224.datacompxl",
 "laion/CLIP-ViT-B-16-laion2B-s34B-b88K","openai/clip-vit-base-patch16"]
out = {}
for i in ids:
    try:
        m = api.model_info(i, files_metadata=True)
        card = m.card_data.to_dict() if m.card_data else {}
        files = [(s.rfilename, s.size, getattr(s,'lfs',None) and s.lfs.sha256) for s in m.siblings or []
                 if s.rfilename.endswith(('.safetensors','.bin','.pt','.pth'))]
        out[i] = dict(resolves=True, sha=m.sha, gated=m.gated, license=card.get("license"),
                      params=(m.safetensors.total if m.safetensors else None), tags=m.tags[:12],
                      weight_files=files)
    except Exception as e:
        out[i] = dict(resolves=False, error=type(e).__name__+": "+str(e)[:120])
json.dump(out, open("experiments/env/ckpt_api.json","w"), indent=1)
for k,v in out.items(): print(k, v.get("resolves"), v.get("gated"), v.get("license"), v.get("params"), (v.get("sha") or v.get("error"))[:10])
