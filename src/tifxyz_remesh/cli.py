"""Command-line interface for tifxyz-remesh.

Examples
--------
  tifxyz-remesh remesh INPUT.tifxyz OUTPUT.tifxyz [--step 20] [--step-mode auto]
  tifxyz-remesh batch INPUT_DIR OUTPUT_DIR [--skip-if-uniform] [--summary-json summary.json]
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


def _is_tifxyz_dir(p: Path) -> bool:
    return p.is_dir() and (p / "x.tif").is_file() and (p / "y.tif").is_file() and (p / "z.tif").is_file()


def _discover_tifxyz(root: Path, recursive: bool = False) -> list[Path]:
    if _is_tifxyz_dir(root):
        return [root]
    found: list[Path] = []
    if recursive:
        for p in sorted(root.rglob("x.tif")):
            d = p.parent
            if _is_tifxyz_dir(d):
                found.append(d)
    else:
        for p in sorted(root.iterdir()):
            if _is_tifxyz_dir(p):
                found.append(p)
    return found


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


def cmd_batch(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    in_root = Path(a.input_dir)
    out_root = Path(a.output_dir)
    if not in_root.is_dir():
        print(f"error: input_dir does not exist or is not a directory: {in_root}", file=sys.stderr)
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    targets = _discover_tifxyz(in_root, recursive=a.recursive)

    items: list[dict] = []
    succeeded = 0
    skipped = 0
    failed = 0

    for src_dir in targets:
        rel = src_dir.relative_to(in_root) if src_dir != in_root else Path(src_dir.name)
        dst_dir = out_root / rel
        t_item = time.perf_counter()
        try:
            src = read_tifxyz(src_dir)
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
            write_tifxyz(dst_dir, res.xyz, res.valid, res.scale, res.meta, write_mask=not a.no_mask, overwrite=a.overwrite)
            entry = {
                "name": str(rel),
                "input": str(src_dir),
                "output": str(dst_dir),
                "status": "skipped" if res.info.get("skipped") else "ok",
                "step": res.step,
                "input_valid": res.info["input_valid"],
                "output_valid": res.info["output_valid"],
                "wall_s": time.perf_counter() - t_item,
            }
            if a.report:
                entry["before"] = grid_metrics(src.xyz, src.valid, res.step)
                entry["after"] = grid_metrics(res.xyz, res.valid, res.step)
                entry["fidelity"] = surface_fidelity(src.xyz, src.valid, res.xyz, res.valid, 1.5 * res.step)
            items.append(entry)
            if res.info.get("skipped"):
                skipped += 1
            else:
                succeeded += 1
        except Exception as exc:
            failed += 1
            items.append({
                "name": str(rel),
                "input": str(src_dir),
                "output": str(dst_dir),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_s": time.perf_counter() - t_item,
            })
            if a.fail_fast:
                break

    summary = {
        "input_dir": str(in_root),
        "output_dir": str(out_root),
        "total": len(targets),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "wall_s": time.perf_counter() - t0,
        "peak_rss_mb": _peak_rss_mb(),
        "items": items,
    }
    text = json.dumps(summary, indent=2, default=float)
    if a.summary_json:
        Path(a.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary_json).write_text(text + "\n")
    print(text)
    return 0 if failed == 0 else 1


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


def _add_remesh_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--step", type=float, default=None, help="target spacing in voxels (default: from meta.json scale)")
    p.add_argument("--step-mode", choices=["auto", "declared", "measured"], default="auto")
    p.add_argument("--iterations", type=int, default=10, help="ARAP iterations")
    p.add_argument("--tear-factor", type=float, default=3.0, help="edges longer than this multiple of the median are treated as tears")
    p.add_argument("--largest-only", action="store_true", help="keep only the largest connected piece")
    p.add_argument(
        "--skip-if-uniform",
        action="store_true",
        help="if the input is already equidistant, write it unchanged instead of re-gridding",
    )
    p.add_argument("--uniform-within-10pct", type=float, default=0.98, help="skip threshold: fraction of edges within +/-10%% of the target step (default 0.98)")
    p.add_argument("--uniform-angle-deg", type=float, default=1.0, help="skip threshold: median angle deviation from 90 degrees must be below this (default 1.0)")
    p.add_argument("--no-mask", action="store_true", help="do not write mask.tif")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--report", action="store_true", help="include before/after metrics in the JSON report")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tifxyz-remesh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("remesh", help="re-grid a tifxyz onto a near-isometric grid")
    r.add_argument("input")
    r.add_argument("output")
    _add_remesh_options(r)
    r.add_argument("--report-json", default=None, help="also write the JSON report to this file")
    r.set_defaults(func=cmd_remesh)

    b = sub.add_parser("batch", help="re-grid every tifxyz segment in a directory")
    b.add_argument("input_dir")
    b.add_argument("output_dir")
    _add_remesh_options(b)
    b.add_argument("--recursive", action="store_true", help="search subdirectories recursively for tifxyz segments")
    b.add_argument("--summary-json", default=None, help="write batch summary JSON to this file")
    b.add_argument("--fail-fast", action="store_true", help="stop on the first failed segment")
    b.set_defaults(func=cmd_batch)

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
