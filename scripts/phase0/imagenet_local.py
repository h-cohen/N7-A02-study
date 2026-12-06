"""Read-only scan for local ImageNet-1k / V2 / R / Sketch / A copies under /data and /storage.
Records path + du size (du wrapped in timeout). Copies nothing. Writes experiments/env/imagenet_local.json."""
import json
import subprocess

CMD = ["find", "/data", "/storage", "-maxdepth", "7",
       "(", "-iname", "*imagenet*", "-o", "-iname", "*ilsvrc*", ")"]


def find_roots():
    try:
        out = subprocess.run(CMD, capture_output=True, text=True, timeout=600).stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        out = out.decode() if isinstance(out, bytes) else out
        print("find timed out; partial results")
    roots = []
    for p in sorted(out.splitlines()):
        if any(p.startswith(r + "/") for r in roots):
            continue  # descendant of an already recorded dir
        roots.append(p)
    return roots


res = {}
for p in find_roots():
    du = subprocess.run(["timeout", "120", "du", "-sh", p], capture_output=True, text=True).stdout.split()
    res[p] = dict(du=du[0] if du else None, readable=subprocess.run(["test", "-r", p]).returncode == 0)
json.dump(dict(scan="find /data /storage -maxdepth 7 (-iname '*imagenet*' -o -iname '*ilsvrc*'); read-only", matches=res),
          open("experiments/env/imagenet_local.json", "w"), indent=1)
for p, v in res.items():
    print(v["du"], p)
print("n_matches", len(res))
