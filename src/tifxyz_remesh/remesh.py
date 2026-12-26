"""Surface-preserving equidistant re-gridding of tifxyz surfaces."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .io import TifxyzSurface, read_tifxyz, write_tifxyz
from .metrics import grid_metrics
from .mesh import arap_parameterize, build_triangulation
from .sample import interpolate_on_lattice

__all__ = ["RemeshResult", "remesh_surface", "remesh_directory", "choose_step", "is_uniform"]


@dataclass
class RemeshResult:
    xyz: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float]
    meta: dict[str, Any]
    step: float
    info: dict[str, Any] = field(default_factory=dict)


def choose_step(surface: TifxyzSurface, step: float | None, step_mode: str) -> tuple[float, str]:
    """Pick the target spacing in voxels.

    ``step_mode``:
    * ``"declared"``: ``1 / scale`` from ``meta.json`` (geometric mean of both axes).
    * ``"measured"``: median edge length of the input grid.
    * ``"auto"`` (default): declared, unless the measured median spacing differs from it
      by more than 1.5x (the mesh lives in a different voxel frame than its scale
      claims, e.g. some PHerc0814 ``tifxyz_flattened`` meshes at ~78 vx with scale 0.05);
      then the measured spacing is used so the output keeps the input resolution.
    """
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
    """Whether ``surface`` is already equidistant and orthogonal at spacing ``step``.

    True when at least ``min_within_10pct`` of grid edges are within +/-10% of ``step``
    and the median corner-angle deviation from 90 degrees is below ``max_angle_dev_deg``.
    """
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
    """Re-grid ``surface`` onto a near-isometric grid with spacing ``step`` voxels.

    Vertices of the output are barycentric interpolations of the input triangles, so
    they lie exactly on the piecewise-linear input surface. Disconnected pieces keep
    their relative placement because every piece is sampled on one common lattice.
    """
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
                "version": "0.1.0",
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
    # start from grid indices scaled to voxels so pinned vertices of disconnected
    # components keep their relative placement during ARAP
    uv_scale = _median_spacing(surface.xyz, surface.valid)
    UV0 = UV0 * uv_scale
    if len(F) == 0:
        raise ValueError("surface has no valid quads")
    t_tri = time.perf_counter()
    U, pinfo = arap_parameterize(V, F, UV0, iterations=iterations)
    t_arap = time.perf_counter()

    # common lattice: origin at min UV, spacing = target
    umin, vmin = U.min(axis=0)
    umax, vmax = U.max(axis=0)
    cols = int(np.floor((umax - umin) / target)) + 1
    rows = int(np.floor((vmax - vmin) / target)) + 1
    if rows * cols > 200_000_000:
        raise ValueError(f"output grid too large: {rows}x{cols}")
    gu = umin + np.arange(cols) * target
    gv = vmin + np.arange(rows) * target
    GU, GV = np.meshgrid(gu, gv)

    out = np.full((rows, cols, 3), -1.0)
    ok = np.zeros((rows, cols), dtype=bool)
    lab = _component_triangles(F, len(V))
    tri_comp = lab[F[:, 0]]
    comps = np.unique(tri_comp)
    comps = sorted(comps, key=lambda c: -int((tri_comp == c).sum()))
    overlap_points = 0
    kept_components = 0
    shifted_components = 0
    sampler_methods: set[str] = set()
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
        # ARAP can unfold a piece beyond its original grid extent, so a smaller
        # piece may land on top of an already placed one. Move such a piece to the
        # right of everything placed so far, separated by an invalid gap, instead
        # of letting the two pieces share lattice cells.
        bu0, bv0 = U[used].min(axis=0)
        bu1, bv1 = U[used].max(axis=0)
        def _hits(x0, y0, x1, y1):
            return any(not (x1 + gap < a0 or x0 - gap > a1 or y1 + gap < b0 or y0 - gap > b1)
                       for a0, b0, a1, b1 in placed_boxes)
        if placed_boxes and _hits(bu0, bv0, bu1, bv1):
            right = max(b[2] for b in placed_boxes) + gap
            U = U.copy()
            U[used, 0] += right - bu0
            bu1 = bu1 + (right - bu0)
            bu0 = right
            shifted_components += 1
            umax = U[:, 0].max()
            cols = int(np.floor((umax - umin) / target)) + 1
            gu = umin + np.arange(cols) * target
            GU, GV = np.meshgrid(gu, gv)
            if cols > ok.shape[1]:
                pad = cols - ok.shape[1]
                out = np.pad(out, ((0, 0), (0, pad), (0, 0)), constant_values=-1.0)
                ok = np.pad(ok, ((0, 0), (0, pad)), constant_values=False)
            if rows * cols > 200_000_000:
                raise ValueError(f"output grid too large: {rows}x{cols}")
        placed_boxes.append((bu0, bv0, bu1, bv1))
        remap = -np.ones(len(V), dtype=np.int64)
        remap[used] = np.arange(len(used))
        # restrict evaluation to the component bounding box
        c0 = max(int(np.searchsorted(gu, U[used, 0].min()) - 1), 0)
        c1 = min(int(np.searchsorted(gu, U[used, 0].max()) + 2), cols)
        r0 = max(int(np.searchsorted(gv, U[used, 1].min()) - 1), 0)
        r1 = min(int(np.searchsorted(gv, U[used, 1].max()) + 2), rows)
        if c1 <= c0 or r1 <= r0:
            continue
        Q = np.stack([GU[r0:r1, c0:c1].ravel(), GV[r0:r1, c0:c1].ravel()], axis=-1)
        P, good, method = interpolate_on_lattice(U[used], remap[Fc], V[used], Q)
        sampler_methods.add(method)
        P = P.reshape(r1 - r0, c1 - c0, 3)
        good = good.reshape(r1 - r0, c1 - c0) & (np.nan_to_num(P[..., 2], nan=-1.0) > 0)
        sub_ok = ok[r0:r1, c0:c1]
        overlap_points += int((good & sub_ok).sum())
        new = good & ~sub_ok
        out[r0:r1, c0:c1][new] = P[new]
        sub_ok |= good
        kept_components += 1
    t_sample = time.perf_counter()

    # crop empty border
    if ok.any():
        rs = np.where(ok.any(axis=1))[0]
        cs = np.where(ok.any(axis=0))[0]
        out = out[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1]
        ok = ok[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1]
    out = np.where(ok[..., None], out, -1.0)

    meta = dict(surface.meta)
    for k in ("area_vx2", "area_cm2"):
        meta.pop(k, None)
    meta["remesh"] = {
        "tool": "tifxyz-remesh",
        "version": "0.1.0",
        "source": str(surface.path) if surface.path else None,
        "source_scale": list(surface.scale),
        "target_step_vx": target,
        "step_source": step_source,
        "method": "ARAP parameterization + barycentric resampling on input triangles",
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
        "sampler": sorted(sampler_methods),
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
