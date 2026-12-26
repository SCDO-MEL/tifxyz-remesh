"""Before/after benchmark of tifxyz-remesh on cached public meshes.

Usage: python benchmarks/bench.py CASE [CASE ...] > out.jsonl
Each case: label=variant_dir[:normalized_variant_dir]
"""
import json, resource, sys, time
from pathlib import Path
import numpy as np
from tifxyz_remesh.io import read_tifxyz, write_tifxyz
from tifxyz_remesh.metrics import grid_metrics, surface_fidelity
from tifxyz_remesh.remesh import remesh_surface

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmarks" / "outputs"

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def keys(m):
    ks = ["u_within_5pct", "v_within_5pct", "within_5pct", "within_10pct", "edge_cv", "edge_p5_ratio", "edge_p95_ratio",
          "angle_dev_median_deg", "angle_dev_p95_deg", "angle_within_5deg", "valid_fraction"]
    return {k: m[k] for k in ks}

for case in sys.argv[1:]:
    label, rest = case.split("=", 1)
    parts = rest.split(":")
    src = ROOT / "sample_data" / "variants" / parts[0]
    s = read_tifxyz(src)
    t = time.perf_counter()
    r = remesh_surface(s)
    dt = time.perf_counter() - t
    b = grid_metrics(s.xyz, s.valid, r.step)
    a = grid_metrics(r.xyz, r.valid, r.step)
    f = surface_fidelity(s.xyz, s.valid, r.xyz, r.valid, 1.5 * r.step)
    rec = {"label": label, "input": parts[0], "shape_in": list(s.shape), "shape_out": list(r.valid.shape),
           "scale_in": list(s.scale), "step": r.step, "step_source": r.info["step_source"],
           "time_s": dt, "peak_rss_mb": peak(), "components": r.info["components"], "components_kept": r.info["components_kept"],
           "overlap": r.info["overlap_lattice_points"], "sampler": r.info["sampler"], "arap": r.info["arap"],
           "before": keys(b), "after": keys(a), "fidelity": f}
    if len(parts) > 1:
        n = read_tifxyz(ROOT / "sample_data" / "variants" / parts[1])
        nstep = float(np.sqrt(n.step[0] * n.step[1]))
        rec["official_normalized"] = {"dir": parts[1], "step_declared": nstep, **keys(grid_metrics(n.xyz, n.valid, r.step))}
    OUT.mkdir(exist_ok=True)
    write_tifxyz(OUT / f"{label}.tifxyz", r.xyz, r.valid, r.scale, r.meta, overwrite=True)
    print(json.dumps(rec, default=float), flush=True)
