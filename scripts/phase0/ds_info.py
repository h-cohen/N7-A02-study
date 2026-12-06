"""Dataset facts from the official WILDS loader. ds_info.py <name> -> experiments/env/ds_<name>.json"""
import sys, json, collections, numpy as np, pandas as pd
# WORKAROUND (verification only): WILDS 2.0.1 fmow_dataset.py calls pd.to_datetime(timestamps); pandas>=3 strict
# parsing rejects the mixed-precision ISO strings ("...T02:48:56.643Z"). Fall back to explicit ISO8601 parsing.
_orig_to_datetime = pd.to_datetime
def _to_datetime(*a, **k):
    try: return _orig_to_datetime(*a, **k)
    except (ValueError, TypeError):
        k.pop("format", None); return _orig_to_datetime(*a, format="ISO8601", **k)
pd.to_datetime = _to_datetime
from wilds import get_dataset
name = sys.argv[1]
ds = get_dataset(dataset=name, root_dir="/data/hadar/radnopt-ssl/data", download=False)
info = dict(name=name, version=ds.version, n_total=len(ds), split_dict=ds.split_dict, n_classes=getattr(ds,"n_classes",None),
            metadata_fields=list(ds.metadata_fields), original_resolution=getattr(ds,"original_resolution",None))
split_arr = ds.split_array; info["split_sizes"] = {k:int((split_arr==v).sum()) for k,v in ds.split_dict.items()}
info["split_names_official"] = dict(getattr(ds,"split_names",{}))
md = ds.metadata_array; y = ds.y_array.numpy()
if name == "waterbirds":
    f = ds.metadata_fields; g = (md[:,f.index("background")]*2+md[:,f.index("y")]).numpy() if False else None
    bg = md[:,0].numpy(); yy = md[:,1].numpy()
    info["group_def"] = "group = (y, background): y in {0 landbird,1 waterbird}, background in {0 land,1 water}; 4 groups"
    info["groups_by_split"] = {k:{f"y{a}_bg{b}":int(((split_arr==v)&(yy==a)&(bg==b)).sum()) for a in (0,1) for b in (0,1)} for k,v in ds.split_dict.items()}
import re
m = re.search(r"License:\s*\n((?:\s+.+\n)+)", type(ds).__doc__ or "")
info["license_from_loader_docstring"] = " ".join(l.strip() for l in m.group(1).splitlines()) if m else None
info["split_scheme"] = getattr(ds, "split_scheme", None)
if name == "fmow":
    f = list(ds.metadata_fields); r = md[:,f.index("region")].numpy()
    names = getattr(ds, "_metadata_map", {}).get("region")
    info["region_names"] = list(names) if names is not None else None
    lab = (lambda i: names[i]) if names is not None else int
    info["regions_by_split"] = {k:{str(lab(i)):int(((split_arr==v)&(r==i)).sum()) for i in np.unique(r)} for k,v in ds.split_dict.items()}
    info["year_range_by_split"] = {k:[int(md[split_arr==v][:,f.index("year")].min()),int(md[split_arr==v][:,f.index("year")].max())] for k,v in ds.split_dict.items() if (split_arr==v).any()}
    info["eval_groupers"] = {k:list(getattr(g,"groupby_fields",[])) for k,g in getattr(ds,"_eval_groupers",{}).items()}
    info["n_regions_incl_Other"] = int(len(np.unique(r)))
img = ds.get_input(0); info["sample_image_size"] = list(img.size) if hasattr(img,"size") else None
info["image_size_samples_per_split"] = {k: [list(ds.get_input(int(i)).size) for i in np.random.RandomState(0).choice(np.where(split_arr==v)[0], 5, replace=False)] for k,v in ds.split_dict.items() if (split_arr==v).any()}
info["loader_patch"] = "pd.to_datetime fallback format='ISO8601' (pandas>=3 strict parsing vs WILDS 2.0.1 fmow_dataset.py L102/L105/L162)"
json.dump(info, open(f"experiments/env/ds_{name}.json","w"), indent=1, default=str)
print(json.dumps(info, indent=1, default=str)[:3500])
