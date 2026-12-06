"""Download a WILDS dataset: dl_wilds.py <name> (root=/data/hadar/radnopt-ssl/data)."""
import sys, time
from wilds import get_dataset
t = time.time()
ds = get_dataset(dataset=sys.argv[1], root_dir="/data/hadar/radnopt-ssl/data", download=True)
print("done", sys.argv[1], "len", len(ds), "sec", round(time.time()-t), flush=True)
