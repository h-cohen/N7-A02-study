"""Merge per-dataset JSONs into experiments/env/datasets.json (no downloads, no data access)."""
import json, datetime
L = lambda f: json.load(open(f"experiments/env/{f}"))
wb, fm, cam = L("ds_waterbirds.json"), L("ds_fmow.json"), L("ds_camelyon17.json")
hf, loc = L("imagenet_hf.json"), L("imagenet_local.json")
REGIONS = fm["region_names"]
def reg(split):  # region -> count for one FMoW split, in loader order
    return {r: fm["regions_by_split"][split][r] for r in REGIONS}
out = dict(
 generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
 data_root="/data/hadar/radnopt-ssl/data", loader=f"wilds {json.load(open('experiments/env/env.json'))['wilds']} (official get_dataset)",
 waterbirds=dict(version=wb["version"], dir="waterbirds_v1.0", splits=wb["split_dict"], split_names=wb["split_names_official"],
   split_sizes=wb["split_sizes"], n_total=wb["n_total"], n_classes=wb["n_classes"], has_id_val="id_val" in wb["split_dict"], has_id_test="id_test" in wb["split_dict"],
   group_def=wb["group_def"], groups_by_split=wb["groups_by_split"],
   group_names_official={"y0_bg0": "landbird on land", "y0_bg1": "landbird on water", "y1_bg0": "waterbird on land", "y1_bg1": "waterbird on water"},
   original_resolution_declared=wb["original_resolution"], image_size_samples=wb["image_size_samples_per_split"],
   license=wb["license_from_loader_docstring"], compressed_size_bytes=489289072),
 fmow=dict(version=fm["version"], dir="fmow_v1.1", splits=fm["split_dict"], split_names=fm["split_names_official"],
   split_sizes=fm["split_sizes"], n_total=fm["n_total"], n_classes=fm["n_classes"], has_id_test="id_test" in fm["split_dict"],
   split_scheme=fm["split_scheme"], year_index_range_by_split=fm["year_range_by_split"], year_index_to_year="year idx i -> 2002+i (loader _metadata_map)",
   regions=REGIONS, regions_by_split={s: reg(s) for s in fm["split_dict"]}, regions_ood_test=reg("test"), regions_id_test=reg("id_test"),
   worst_region_official_ignores=["Other"], eval_groupers=fm["eval_groupers"],
   original_resolution_declared=fm["original_resolution"], image_size_samples=fm["image_size_samples_per_split"],
   license=fm["license_from_loader_docstring"], compressed_size_bytes=53893501163,
   loader_patch_needed=fm["loader_patch"]),
 camelyon17=dict(metadata_only=True, downloaded=False, local_copy_present=cam["local_copy_present"], versions=cam["versions"],
   splits=cam["split_dict_in_class"], split_names=cam["split_names_in_class"], n_classes=cam["n_classes_from_source"],
   original_resolution=cam["original_resolution_from_source"], license=cam["license_from_loader_docstring"], eval_grouper_fields=cam["eval_grouper_fields"]),
 imagenet=dict(local_scan=loc["scan"], local_matches=loc["matches"],
   full_imagenet1k_or_shifts_local=any(("imagenet100" not in p and "imagenette" not in p) for p in loc["matches"]),
   hf_dataset_ids=hf, note="ILSVRC/imagenet-1k is gated (auto) -> needs HF token + accepted terms; HF_TOKEN unset"),
)
json.dump(out, open("experiments/env/datasets.json", "w"), indent=1)
print("ok", {k: (len(v) if isinstance(v, dict) else v) for k, v in out.items()})
