"""Surface-preserving equidistant re-gridding of tifxyz surfaces."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .io import TifxyzSurface, read_tifxyz, write_tifxyz
from .metrics import grid_metrics
from .mesh import arap_parameterize, build_triangulation
from .sample import rasterize_on_lattice

__all__ = ["RemeshResult", "remesh_surface", "remesh_directory", "choose_step", "is_uniform"]

VERSION = "0.2.0"


@dataclass
class RemeshResult:
    xyz: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float]
    meta: dict[str, Any]
    step: float
    info: dict[str, Any] = field(default_factory=dict)


def choose_step(surface: TifxyzSurface, step: float | None, step_mode: str) -> tuple[float, str]:
    """Pick the target spacing in voxels."""
    if step is not None:
        return float(step), "user"
    declared = float(np.sqrt(surface.step[0] * surface.step[1]))
    xyz, valid = surface.xyz, surface.valid
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[valid[:, 1:] & valid[:, :-1]]
    ev = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1)[valid[1:, :] & valid[:-1, :]]
    measured = float(np.median(np.concatenate([eh, ev])))
    if step_mode == "declared":
        return declared, "declared"
    if step_mode == "measured":
        return measured, "measured"
    if step_mode != "auto":
        raise ValueError(f"unknown step_mode {step_mode!r}")
    ratio = measured / declared
    if ratio > 1.5 or ratio < 1 / 1.5:
        return measured, "measured (declared scale inconsistent with geometry)"
    return declared, "declared"


def _median_spacing(xyz: np.ndarray, valid: np.ndarray) -> float:
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[valid[:, 1:] & valid[:, :-1]]
    ev = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1)[valid[1:, :] & valid[:-1, :]]
    if len(eh) + len(ev) == 0:
        return 1.0
    return float(np.median(np.concatenate([eh, ev])))


def _component_triangles(F: np.ndarray, n: int) -> np.ndarray:
    I = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    J = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    G = sp.coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    return lab


def is_uniform(
    surface: TifxyzSurface,
    step: float,
    *,
    min_within_10pct: float = 0.98,
    max_angle_dev_deg: float = 1.0,
) -> tuple[bool, dict[str, Any]]:
    """Whether surface is already equidistant and orthogonal at spacing step."""
    m = grid_metrics(surface.xyz, surface.valid, step)
    ok = bool(m["within_10pct"] >= min_within_10pct and m["angle_dev_median_deg"] < max_angle_dev_deg)
    return ok, {"within_10pct": m["within_10pct"], "angle_dev_median_deg": m["angle_dev_median_deg"]}


def remesh_surface(
    surface: TifxyzSurface,
    *,
    step: float | None = None,
    step_mode: str = "auto",
    iterations: int = 10,
    tear_factor: float = 3.0,
    min_component_area_steps: float = 4.0,
    keep_largest_only: bool = False,
    skip_if_uniform: bool = False,
    uniform_within_10pct: float = 0.98,
    uniform_angle_deg: float = 1.0,
) -> RemeshResult:
    """Re-grid surface onto a regular near-isometric lattice at spacing step."""
    t0 = time.perf_counter()
    target, step_source = choose_step(surface, step, step_mode)
    if skip_if_uniform:
        uniform, um = is_uniform(
            surface, target, min_within_10pct=uniform_within_10pct, max_angle_dev_deg=uniform_angle_deg
        )
        if uniform:
            meta = dict(surface.meta)
            meta["remesh"] = {
                "tool": "tifxyz-remesh",
                "version": VERSION,
                "source": str(surface.path) if surface.path else None,
                "source_scale": list(surface.scale),
                "target_step_vx": target,
                "step_source": step_source,
                "skipped": True,
                "reason": "input already uniform",
                "input_within_10pct": um["within_10pct"],
                "input_angle_dev_median_deg": um["angle_dev_median_deg"],
            }
            info = {
                "step": target,
                "step_source": step_source,
                "skipped": True,
                "input_shape": list(surface.shape),
                "output_shape": list(surface.shape),
                "input_valid": int(surface.valid.sum()),
                "output_valid": int(surface.valid.sum()),
                "uniformity": um,
                "time_total_s": time.perf_counter() - t0,
            }
            return RemeshResult(
                xyz=np.where(surface.valid[..., None], surface.xyz, -1.0).copy(),
                valid=surface.valid.copy(),
                scale=tuple(surface.scale),
                meta=meta,
                step=target,
                info=info,
            )

    V, F, UV0 = build_triangulation(surface.xyz, surface.valid, tear_factor=tear_factor)
    uv_scale = _median_spacing(surface.xyz, surface.valid)
    UV0 = UV0 * uv_scale
    if len(F) == 0:
        raise ValueError("surface has no valid quads")
    t_tri = time.perf_counter()

    U, pinfo = arap_parameterize(V, F, UV0, iterations=iterations)
    del UV0
    t_arap = time.perf_counter()

    umin = float(U[:, 0].min())
    vmin = float(U[:, 1].min())
    umax = float(U[:, 0].max())
    vmax = float(U[:, 1].max())
    cols = int(np.floor((umax - umin) / target)) + 1
    rows = int(np.floor((vmax - vmin) / target)) + 1
    if rows * cols > 200_000_000:
        raise ValueError(f"output grid too large: {rows}x{cols}")

    out = np.full((rows, cols, 3), -1.0, dtype=np.float32)
    ok = np.zeros((rows, cols), dtype=bool)
    lab = _component_triangles(F, len(V))
    tri_comp = lab[F[:, 0]]
    comps, comp_counts = np.unique(tri_comp, return_counts=True)
    comps = comps[np.argsort(-comp_counts)]

    overlap_points = 0
    kept_components = 0
    shifted_components = 0
    placed_boxes: list[tuple[float, float, float, float]] = []
    gap = 3.0 * target

    for c in comps:
        fm = tri_comp == c
        Fc = F[fm]
        area = 0.5 * np.abs(
            (U[Fc[:, 1], 0] - U[Fc[:, 0], 0]) * (U[Fc[:, 2], 1] - U[Fc[:, 0], 1])
            - (U[Fc[:, 2], 0] - U[Fc[:, 0], 0]) * (U[Fc[:, 1], 1] - U[Fc[:, 0], 1])
        ).sum()
        if area < min_component_area_steps * target * target:
            continue
        if keep_largest_only and kept_components > 0:
            break
        used = np.unique(Fc)
        bu0 = float(U[used, 0].min())
        bv0 = float(U[used, 1].min())
        bu1 = float(U[used, 0].max())
        bv1 = float(U[used, 1].max())

        def _hits(x0: float, y0: float, x1: float, y1: float) -> bool:
            return any(
                not (x1 + gap < a0 or x0 - gap > a1 or y1 + gap < b0 or y0 - gap > b1)
                for a0, b0, a1, b1 in placed_boxes
            )

        if placed_boxes and _hits(bu0, bv0, bu1, bv1):
            right = max(b[2] for b in placed_boxes) + gap
            shift = right - bu0
            U[used, 0] += shift
            bu1 += shift
            bu0 = right
            shifted_components += 1
            if bu1 > umax:
                umax = bu1
                new_cols = int(np.floor((umax - umin) / target)) + 1
                if new_cols > cols:
                    if rows * new_cols > 200_000_000:
                        raise ValueError(f"output grid too large: {rows}x{new_cols}")
                    pad = new_cols - cols
                    out = np.pad(out, ((0, 0), (0, pad), (0, 0)), constant_values=-1.0)
                    ok = np.pad(ok, ((0, 0), (0, pad)), constant_values=False)
                    cols = new_cols
        placed_boxes.append((bu0, bv0, bu1, bv1))

        c0 = max(int(np.floor((bu0 - umin) / target)) - 1, 0)
        c1 = min(int(np.ceil((bu1 - umin) / target)) + 2, cols)
        r0 = max(int(np.floor((bv0 - vmin) / target)) - 1, 0)
        r1 = min(int(np.ceil((bv1 - vmin) / target)) + 2, rows)
        if c1 <= c0 or r1 <= r0:
            continue

        P, good = rasterize_on_lattice(
            U, Fc, V, umin + c0 * target, vmin + r0 * target, target, r1 - r0, c1 - c0
        )
        sub_ok = ok[r0:r1, c0:c1]
        overlap_points += int((good & sub_ok).sum())
        new = good & ~sub_ok
        out[r0:r1, c0:c1][new] = P[new]
        sub_ok |= good
        kept_components += 1
    t_sample = time.perf_counter()

    if ok.any():
        rs = np.where(ok.any(axis=1))[0]
        cs = np.where(ok.any(axis=0))[0]
        out = out[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1]
        ok = ok[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1]
    out = np.where(ok[..., None], out, np.float32(-1.0))

    meta = dict(surface.meta)
    for k in ("area_vx2", "area_cm2"):
        meta.pop(k, None)
    meta["remesh"] = {
        "tool": "tifxyz-remesh",
        "version": VERSION,
        "source": str(surface.path) if surface.path else None,
        "source_scale": list(surface.scale),
        "target_step_vx": target,
        "step_source": step_source,
        "method": "ARAP parameterization + barycentric rasterization on input triangles",
    }
    if "uuid" in meta:
        meta["uuid"] = f"{meta['uuid']}_remesh"
    info = {
        "step": target,
        "step_source": step_source,
        "skipped": False,
        "input_shape": list(surface.shape),
        "output_shape": list(ok.shape),
        "input_valid": int(surface.valid.sum()),
        "output_valid": int(ok.sum()),
        "components": int(len(comps)),
        "components_kept": kept_components,
        "sampler": ["rasterize"],
        "overlap_lattice_points": overlap_points,
        "shifted_components": shifted_components,
        "arap": pinfo,
        "time_triangulate_s": t_tri - t0,
        "time_arap_s": t_arap - t_tri,
        "time_sample_s": t_sample - t_arap,
        "time_total_s": time.perf_counter() - t0,
    }
    return RemeshResult(xyz=out, valid=ok, scale=(1.0 / target, 1.0 / target), meta=meta, step=target, info=info)


def remesh_directory(
    src: str | os.PathLike,
    dst: str | os.PathLike,
    *,
    overwrite: bool = False,
    write_mask: bool = True,
    **kwargs: Any,
) -> RemeshResult:
    surface = read_tifxyz(src)
    res = remesh_surface(surface, **kwargs)
    write_tifxyz(dst, res.xyz, res.valid, res.scale, res.meta, write_mask=write_mask, overwrite=overwrite)
    return res
