"""Command-line interface for tifxyz-remesh.

Examples
--------
  tifxyz-remesh remesh INPUT.tifxyz OUTPUT.tifxyz [--step 20] [--step-mode auto]
  tifxyz-remesh metrics SURFACE.tifxyz [--step 20]
  tifxyz-remesh compare BEFORE.tifxyz AFTER.tifxyz
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .io import read_tifxyz, write_tifxyz
from .metrics import grid_metrics, surface_fidelity
from .remesh import remesh_surface


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / 1024.0 if sys.platform != "darwin" else ru / 1024.0**2


def cmd_remesh(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    src = read_tifxyz(a.input)
    res = remesh_surface(
        src,
        step=a.step,
        step_mode=a.step_mode,
        iterations=a.iterations,
        tear_factor=a.tear_factor,
        keep_largest_only=a.largest_only,
        skip_if_uniform=a.skip_if_uniform,
        uniform_within_10pct=a.uniform_within_10pct,
        uniform_angle_deg=a.uniform_angle_deg,
    )
    write_tifxyz(a.output, res.xyz, res.valid, res.scale, res.meta, write_mask=not a.no_mask, overwrite=a.overwrite)
    report = {"input": str(a.input), "output": str(a.output), **res.info}
    if a.report:
        before = grid_metrics(src.xyz, src.valid, res.step)
        after = grid_metrics(res.xyz, res.valid, res.step)
        fid = surface_fidelity(src.xyz, src.valid, res.xyz, res.valid, 1.5 * res.step)
        report.update({"before": before, "after": after, "fidelity": fid})
    report["wall_s"] = time.perf_counter() - t0
    report["peak_rss_mb"] = _peak_rss_mb()
    text = json.dumps(report, indent=2, default=float)
    if a.report_json:
        Path(a.report_json).write_text(text + "\n")
    print(text)
    return 0


def cmd_metrics(a: argparse.Namespace) -> int:
    s = read_tifxyz(a.input)
    step = a.step if a.step else float(np.sqrt(s.step[0] * s.step[1]))
    print(json.dumps({"input": str(a.input), "step": step, **grid_metrics(s.xyz, s.valid, step)}, indent=2))
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    b = read_tifxyz(a.before)
    c = read_tifxyz(a.after)
    step = a.step if a.step else float(np.sqrt(c.step[0] * c.step[1]))
    out = {
        "step": step,
        "before": grid_metrics(b.xyz, b.valid, step),
        "after": grid_metrics(c.xyz, c.valid, step),
        "fidelity": surface_fidelity(b.xyz, b.valid, c.xyz, c.valid, 1.5 * step),
    }
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tifxyz-remesh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("remesh", help="re-grid a tifxyz onto a near-isometric grid")
    r.add_argument("input")
    r.add_argument("output")
    r.add_argument("--step", type=float, default=None, help="target spacing in voxels (default: from meta.json scale)")
    r.add_argument("--step-mode", choices=["auto", "declared", "measured"], default="auto")
    r.add_argument("--iterations", type=int, default=10, help="ARAP iterations")
    r.add_argument("--tear-factor", type=float, default=3.0, help="edges longer than this multiple of the median are treated as tears")
    r.add_argument("--largest-only", action="store_true", help="keep only the largest connected piece")
    r.add_argument(
        "--skip-if-uniform",
        action="store_true",
        help="if the input is already equidistant, write it unchanged instead of re-gridding",
    )
    r.add_argument("--uniform-within-10pct", type=float, default=0.98, help="skip threshold: fraction of edges within +/-10%% of the target step (default 0.98)")
    r.add_argument("--uniform-angle-deg", type=float, default=1.0, help="skip threshold: median angle deviation from 90 degrees must be below this (default 1.0)")
    r.add_argument("--no-mask", action="store_true", help="do not write mask.tif")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--report", action="store_true", help="include before/after metrics in the JSON report")
    r.add_argument("--report-json", default=None, help="also write the JSON report to this file")
    r.set_defaults(func=cmd_remesh)

    m = sub.add_parser("metrics", help="print grid uniformity metrics of a tifxyz")
    m.add_argument("input")
    m.add_argument("--step", type=float, default=None)
    m.set_defaults(func=cmd_metrics)

    c = sub.add_parser("compare", help="compare two tifxyz surfaces (before/after)")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--step", type=float, default=None)
    c.set_defaults(func=cmd_compare)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
