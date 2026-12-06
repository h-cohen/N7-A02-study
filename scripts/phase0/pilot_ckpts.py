"""Download pilot weights, sha256 them, smoke forward on CPU. Writes experiments/env/pilot_ckpts.json."""
import json, hashlib, torch, os
from huggingface_hub import snapshot_download
from transformers import AutoModel, ViTMAEModel
out = {}
def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1<<24), b''): h.update(b)
    return h.hexdigest()
torch.manual_seed(0); x = torch.randn(2,3,224,224)
for rid in ["facebook/dinov2-base","facebook/vit-mae-base"]:
    d = snapshot_download(rid, allow_patterns=["*.safetensors","*.json","README.md"])
    files = {f: sha(os.path.join(d,f)) for f in os.listdir(d) if f.endswith(".safetensors")}
    r = dict(snapshot=os.path.basename(d), sha256=files,
             preprocessor=json.load(open(os.path.join(d,"preprocessor_config.json"))))
    if "mae" in rid:
        m = ViTMAEModel.from_pretrained(rid, mask_ratio=0.0).eval()
    else:
        m = AutoModel.from_pretrained(rid).eval()
    with torch.no_grad(): o = m(pixel_values=x)
    r["last_hidden_state"] = list(o.last_hidden_state.shape)
    r["pooler_output"] = list(o.pooler_output.shape) if getattr(o,"pooler_output",None) is not None else None
    r["hidden_size"] = m.config.hidden_size
    r["finite"] = bool(torch.isfinite(o.last_hidden_state).all())
    out[rid] = r
json.dump(out, open("experiments/env/pilot_ckpts.json","w"), indent=1)
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='preprocessor'} for k,v in out.items()}, indent=1))
