"""Grid-quality and surface-fidelity metrics for tifxyz surfaces."""
from __future__ import annotations

import numpy as np
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree

from .mesh import build_triangulation


def _pct(a: np.ndarray, q) -> list[float]:
    return [float(x) for x in np.percentile(a, q)] if len(a) else [float("nan")] * len(q)


def grid_metrics(xyz: np.ndarray, valid: np.ndarray, step: float | tuple[float, float]) -> dict:
    """Edge-length uniformity and orthogonality of a tifxyz grid.

    Edges are counted only when both endpoints are valid. ``step`` is the target
    spacing in voxels (scalar or (column step, row step)).
    """
    su, sv = (step, step) if np.isscalar(step) else step
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    vh = valid[:, 1:] & valid[:, :-1]
    ev = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1)
    vv = valid[1:, :] & valid[:-1, :]
    H = eh[vh] / su
    V = ev[vv] / sv
    # corner angle between +col and +row edges at vertex (r, c)
    u = xyz[:-1, 1:] - xyz[:-1, :-1]
    w = xyz[1:, :-1] - xyz[:-1, :-1]
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    nu = np.linalg.norm(u, axis=-1)
    nw = np.linalg.norm(w, axis=-1)
    ok &= (nu > 0) & (nw > 0)
    cos = np.einsum("ijk,ijk->ij", u, w) / np.maximum(nu * nw, 1e-12)
    ang = np.abs(np.degrees(np.arccos(np.clip(cos[ok], -1, 1))) - 90.0)
    out: dict = {"n_u_edges": int(len(H)), "n_v_edges": int(len(V)), "valid_fraction": float(valid.mean())}
    for name, A in (("u", H), ("v", V)):
        out[f"{name}_within_5pct"] = float(np.mean(np.abs(A - 1) <= 0.05)) if len(A) else float("nan")
        out[f"{name}_within_10pct"] = float(np.mean(np.abs(A - 1) <= 0.10)) if len(A) else float("nan")
        out[f"{name}_median_ratio"] = float(np.median(A)) if len(A) else float("nan")
        p5, p95 = _pct(A, [5, 95])
        out[f"{name}_p5_ratio"], out[f"{name}_p95_ratio"] = p5, p95
    allr = np.concatenate([H, V])
    out["within_5pct"] = float(np.mean(np.abs(allr - 1) <= 0.05))
    out["within_10pct"] = float(np.mean(np.abs(allr - 1) <= 0.10))
    out["edge_cv"] = float(allr.std() / allr.mean())
    p5, p50, p95 = _pct(allr, [5, 50, 95])
    out["edge_p5_ratio"], out["edge_median_ratio"], out["edge_p95_ratio"] = p5, p50, p95
    out["angle_dev_median_deg"] = float(np.median(ang)) if len(ang) else float("nan")
    out["angle_dev_p95_deg"] = float(np.percentile(ang, 95)) if len(ang) else float("nan")
    out["angle_within_5deg"] = float(np.mean(ang <= 5)) if len(ang) else float("nan")
    return out


def _closest_on_triangles(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Closest points on triangles (A,B,C) to P (vectorized, Ericson)."""
    ab, ac, ap = B - A, C - A, P - A
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-20, 1e-20, denom)
    v = vb / denom
    w = vc / denom
    Q = A + v[:, None] * ab + w[:, None] * ac

    def seg(P0, P1):
        d = P1 - P0
        t = np.einsum("ij,ij->i", P - P0, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-20)
        t = np.clip(t, 0, 1)
        return P0 + t[:, None] * d

    m = (d1 <= 0) & (d2 <= 0)
    Q[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3)
    Q[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6)
    Q[m] = C[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    if m.any():
        Q[m] = seg(A, B)[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    if m.any():
        Q[m] = seg(A, C)[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    if m.any():
        Q[m] = seg(B, C)[m]
    return Q


def distance_to_surface(points: np.ndarray, xyz: np.ndarray, valid: np.ndarray, k: int = 64) -> np.ndarray:
    """Distance from each point to the triangulated surface (nearest of k candidate triangles)."""
    V, F, _ = build_triangulation(xyz, valid, tear_factor=np.inf)
    cent = V[F].mean(axis=1)
    tree = cKDTree(cent)
    kk_max = min(k, len(F))
    best = np.full(len(points), np.inf)
    chunk = 100_000
    for start in range(0, len(points), chunk):
        pts = points[start : start + chunk]
        _, idx = tree.query(pts, k=kk_max)
        if kk_max == 1:
            idx = idx[:, None]
        b = np.full(len(pts), np.inf)
        for kk in range(idx.shape[1]):
            f = F[idx[:, kk]]
            Q = _closest_on_triangles(pts, V[f[:, 0]], V[f[:, 1]], V[f[:, 2]])
            b = np.minimum(b, np.linalg.norm(pts - Q, axis=-1))
        best[start : start + chunk] = b
    return best


def surface_fidelity(
    src_xyz: np.ndarray,
    src_valid: np.ndarray,
    out_xyz: np.ndarray,
    out_valid: np.ndarray,
    coverage_radius: float,
) -> dict:
    """Two-sided fidelity between input and output surfaces.

    * ``out_to_src``: output vertices -> input surface (should be ~0 by construction).
    * ``src_to_out``: input vertices -> output surface, restricted to input vertices
      within ``coverage_radius`` of some output vertex (so trimmed borders / dropped
      tiny components do not dominate).
    """
    op = out_xyz[out_valid]
    sp_ = src_xyz[src_valid]
    d_os = distance_to_surface(op, src_xyz, src_valid)
    tree_out = cKDTree(op)
    dnear, _ = tree_out.query(sp_, k=1)
    covered = dnear <= coverage_radius
    d_so = distance_to_surface(sp_[covered], out_xyz, out_valid) if covered.any() else np.array([np.nan])
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "out_to_src_rms": float(np.sqrt(np.mean(d_os**2))),
        "out_to_src_p99": q(d_os, 99),
        "out_to_src_max": float(d_os.max()),
        "src_to_out_rms": float(np.sqrt(np.nanmean(d_so**2))),
        "src_to_out_p99": q(d_so, 99),
        "src_coverage_fraction": float(covered.mean()),
    }
