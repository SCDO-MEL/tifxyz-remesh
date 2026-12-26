import json
import numpy as np
from tifxyz_remesh.io import read_tifxyz
from tifxyz_remesh.metrics import distance_to_surface
rows = [json.loads(l) for l in open("benchmarks/results.jsonl")]
out = []
for d in rows:
    s = read_tifxyz("sample_data/variants/" + d["input"])
    o = read_tifxyz(f"benchmarks/outputs/{d['label']}.tifxyz")
    pts = o.xyz[o.valid]
    dist = distance_to_surface(pts, s.xyz, s.valid, k=64)
    rec = {"label": d["label"], "n": int(len(dist)),
           "rms": float(np.sqrt(np.mean(dist**2))), "p99": float(np.percentile(dist, 99)),
           "max": float(dist.max()), "gt_0p1": int((dist > 0.1).sum()), "gt_1": int((dist > 1).sum())}
    out.append(rec)
    print(json.dumps(rec), flush=True)
json.dump(out, open("benchmarks/fidelity_k64.json", "w"), indent=1)
