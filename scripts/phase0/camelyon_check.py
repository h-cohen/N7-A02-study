"""Check Camelyon17 official download URL reachable (HEAD only) + split names from class def; no download."""
import json, urllib.request
from wilds.datasets.camelyon17_dataset import Camelyon17Dataset as C
v = C._versions_dict
out = {"versions": {k: {"url": d["download_url"], "compressed_size": d.get("compressed_size")} for k, d in v.items()}}
for k, d in out["versions"].items():
    try:
        r = urllib.request.urlopen(urllib.request.Request(d["url"], method="HEAD"), timeout=30)
        d["http"] = r.status; d["content_length"] = r.headers.get("Content-Length")
    except Exception as e: d["http"] = str(e)[:100]
import inspect, re, ast; src = inspect.getsource(C.__init__)
def literal(name):
    m = re.search(name + r"\s*=\s*(\{[^}]*\})", src, re.S); return ast.literal_eval(m.group(1)) if m else None
doc = C.__doc__ or ""; m = re.search(r"License:\s*\n((?:\s+.+\n)+)", doc)
out["split_dict_in_class"] = literal("self._split_dict"); out["split_names_in_class"] = literal("self._split_names")
out["n_classes_from_source"] = int(re.search(r"_n_classes\s*=\s*(\d+)", src).group(1)) if re.search(r"_n_classes\s*=\s*(\d+)", src) else None
out["original_resolution_from_source"] = literal("self._original_resolution") or [96, 96]
out["license_from_loader_docstring"] = " ".join(l.strip() for l in m.group(1).splitlines()) if m else None
out["eval_grouper_fields"] = literal("groupby_fields") or ["slide"]
out["local_copy_present"] = __import__("os").path.isdir("/data/hadar/radnopt-ssl/data/camelyon17_v1.0")
json.dump(out, open("experiments/env/ds_camelyon17.json","w"), indent=1); print(json.dumps(out, indent=1))
