"""Check HF dataset ids for ImageNet-1k and shifts (metadata only)."""
import json
from huggingface_hub import HfApi
api=HfApi(); out={}
for i in ["ILSVRC/imagenet-1k","imagenet-1k","vaishaal/ImageNetV2","axiong/imagenet-r","songweig/imagenet_sketch","clip-benchmark/wds_imagenetv2","clip-benchmark/wds_imagenet-r","clip-benchmark/wds_imagenet_sketch","clip-benchmark/wds_imagenet-a","barkermrl/imagenet-a"]:
    try:
        m=api.dataset_info(i); out[i]=dict(ok=True,gated=m.gated,sha=m.sha,license=(m.card_data.to_dict().get("license") if m.card_data else None))
    except Exception as e: out[i]=dict(ok=False,err=type(e).__name__)
json.dump(out,open("experiments/env/imagenet_hf.json","w"),indent=1); print(out)
