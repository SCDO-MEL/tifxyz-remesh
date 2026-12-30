#!/usr/bin/env python3
"""Single-mesh isolated worker for v0.2 multi-scroll benchmark."""
import gc, json, resource, sys, time
import numpy as np
from tifxyz_remesh.io import read_tifxyz, write_tifxyz
from tifxyz_remesh.metrics import distance_to_surface, grid_metrics
from tifxyz_remesh.remesh import is_uniform, remesh_surface

mode = sys.argv[1]
if mode == "remesh":
    scroll, seg, src_path, norm_path, tmp_out = sys.argv[2:7]
    s = read_tifxyz(src_path)
    t0 = time.perf_counter()
    res = remesh_surface(s)
    dt = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    skip_trig, _ = is_uniform(s, res.step)
    gm_orig = grid_metrics(s.xyz, s.valid, res.step)
    gm_rem = grid_metrics(res.xyz, res.valid, res.step)
    step = float(res.step)
    in_valid = int(res.info["input_valid"])
    out_valid = int(res.info["output_valid"])
    write_tifxyz(tmp_out, res.xyz, res.valid, res.scale, res.meta, overwrite=True)
    del s, res
    gc.collect()
    gm_norm = None
    if norm_path != "-":
        sn = read_tifxyz(norm_path)
        gm_norm = grid_metrics(sn.xyz, sn.valid, step)
        del sn
    print(json.dumps({
        "scroll": scroll,
        "segment": seg,
        "step": round(step, 2),
        "valid_in": in_valid,
        "valid_out": out_valid,
        "skip_if_uniform": bool(skip_trig),
        "orig_w10": round(gm_orig["within_10pct"], 4),
        "norm_w10": round(gm_norm["within_10pct"], 4) if gm_norm else None,
        "rem_w10": round(gm_rem["within_10pct"], 4),
        "orig_cv": round(gm_orig["edge_cv"], 4),
        "norm_cv": round(gm_norm["edge_cv"], 4) if gm_norm else None,
        "rem_cv": round(gm_rem["edge_cv"], 4),
        "orig_ang": round(gm_orig["angle_dev_median_deg"], 2),
        "norm_ang": round(gm_norm["angle_dev_median_deg"], 2) if gm_norm else None,
        "rem_ang": round(gm_rem["angle_dev_median_deg"], 2),
        "time_s": round(dt, 2),
        "rss_mb": round(rss, 1),
    }))
elif mode == "fidelity":
    src_path, out_path = sys.argv[2:4]
    s = read_tifxyz(src_path)
    r = read_tifxyz(out_path)
    d = distance_to_surface(r.xyz[r.valid], s.xyz, s.valid, k=64)
    print(json.dumps({
        "drift_rms": round(float(np.sqrt(np.mean(d ** 2))), 6),
        "drift_p99": round(float(np.percentile(d, 99)), 6),
        "drift_max": round(float(d.max()), 6),
    }))
