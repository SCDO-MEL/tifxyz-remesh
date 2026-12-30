"""Locate lattice points in a UV triangulation and interpolate 3D positions.

Provides direct vectorized triangle-bbox rasterization onto a regular lattice
(rasterize_on_lattice), which runs in O(m) time with bounded memory and handles
flipped or overlapping boundary triangles without a KD-tree. Also retains
interpolate_on_lattice for arbitrary scattered query points.
"""
from __future__ import annotations

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.spatial import cKDTree


def _barycentric(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    v0 = B - A
    v1 = C - A
    v2 = P - A
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, np.nan, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    return u, v, w


def rasterize_on_lattice(
    U: np.ndarray,
    F: np.ndarray,
    V: np.ndarray,
    umin: float,
    vmin: float,
    step: float,
    rows: int,
    cols: int,
    *,
    chunk_size: int = 200_000,
    eps: float = -1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize 2D UV triangles directly onto a regular (rows, cols) lattice."""
    out = np.full((rows, cols, V.shape[1]), -1.0, dtype=np.float32)
    ok = np.zeros((rows, cols), dtype=bool)
    if len(F) == 0 or rows <= 0 or cols <= 0:
        return out, ok

    inv_step = 1.0 / step
    bbox_eps = 1e-9

    for start in range(0, len(F), chunk_size):
        Fc = F[start : start + chunk_size]
        f0, f1, f2 = Fc[:, 0], Fc[:, 1], Fc[:, 2]
        au, av = U[f0, 0], U[f0, 1]
        bu, bv = U[f1, 0], U[f1, 1]
        cu, cv = U[f2, 0], U[f2, 1]

        d0x = bu - au
        d0y = bv - av
        d1x = cu - au
        d1y = cv - av
        det = d0x * d1y - d0y * d1x
        valid_tri = np.abs(det) > 1e-18

        u_lo = np.minimum(np.minimum(au, bu), cu)
        u_hi = np.maximum(np.maximum(au, bu), cu)
        v_lo = np.minimum(np.minimum(av, bv), cv)
        v_hi = np.maximum(np.maximum(av, bv), cv)

        c0 = np.maximum(0, np.ceil((u_lo - umin) * inv_step - bbox_eps).astype(np.int64))
        c1 = np.minimum(cols - 1, np.floor((u_hi - umin) * inv_step + bbox_eps).astype(np.int64))
        r0 = np.maximum(0, np.ceil((v_lo - vmin) * inv_step - bbox_eps).astype(np.int64))
        r1 = np.minimum(rows - 1, np.floor((v_hi - vmin) * inv_step + bbox_eps).astype(np.int64))

        nc = np.maximum(0, c1 - c0 + 1)
        nr = np.maximum(0, r1 - r0 + 1)
        cnt = np.where(valid_tri, nr * nc, 0)

        normal = (cnt > 0) & (cnt <= 4096)
        if normal.any():
            idx_n = np.nonzero(normal)[0]
            cnt_n = cnt[idx_n]
            nc_n = nc[idx_n]
            r0_n = r0[idx_n]
            c0_n = c0[idx_n]

            offsets = np.cumsum(cnt_n)
            pair_cap = 4_000_000
            pos = 0
            while pos < len(idx_n):
                base = int(offsets[pos - 1]) if pos > 0 else 0
                end = int(np.searchsorted(offsets, base + pair_cap, side="right"))
                if end <= pos:
                    end = pos + 1
                sub_idx = idx_n[pos:end]
                sub_cnt = cnt_n[pos:end]
                sub_nc = nc_n[pos:end]
                sub_r0 = r0_n[pos:end]
                sub_c0 = c0_n[pos:end]
                sub_tot = int(sub_cnt.sum())

                tri_rep = np.repeat(sub_idx, sub_cnt)
                cum = np.cumsum(sub_cnt) - sub_cnt
                local_k = np.arange(sub_tot, dtype=np.int64) - np.repeat(cum, sub_cnt)
                nc_rep = np.repeat(sub_nc, sub_cnt)
                rr = np.repeat(sub_r0, sub_cnt) + (local_k // nc_rep)
                cc = np.repeat(sub_c0, sub_cnt) + (local_k % nc_rep)

                pu = umin + cc * step
                pv = vmin + rr * step
                px = pu - au[tri_rep]
                py = pv - av[tri_rep]
                inv_det = 1.0 / det[tri_rep]
                bv_w = (px * d1y[tri_rep] - py * d1x[tri_rep]) * inv_det
                cw_w = (d0x[tri_rep] * py - d0y[tri_rep] * px) * inv_det
                au_w = 1.0 - bv_w - cw_w

                inside = (au_w >= eps) & (bv_w >= eps) & (cw_w >= eps)
                if inside.any():
                    ti = tri_rep[inside]
                    ri = rr[inside]
                    ci = cc[inside]
                    wa = au_w[inside, None]
                    wb = bv_w[inside, None]
                    wc = cw_w[inside, None]
                    pts = wa * V[f0[ti]] + wb * V[f1[ti]] + wc * V[f2[ti]]
                    good_z = np.isfinite(pts).all(axis=-1) & (pts[:, 2] > 0)
                    if good_z.any():
                        out[ri[good_z], ci[good_z]] = pts[good_z].astype(np.float32)
                        ok[ri[good_z], ci[good_z]] = True
                pos = end

        giant = cnt > 4096
        if giant.any():
            for t in np.nonzero(giant)[0]:
                rr_g = np.arange(r0[t], r1[t] + 1)
                cc_g = np.arange(c0[t], c1[t] + 1)
                pu = (umin + cc_g * step)[None, :]
                pv = (vmin + rr_g * step)[:, None]
                px = pu - au[t]
                py = pv - av[t]
                inv_det = 1.0 / det[t]
                bv_w = (px * d1y[t] - py * d1x[t]) * inv_det
                cw_w = (d0x[t] * py - d0y[t] * px) * inv_det
                au_w = 1.0 - bv_w - cw_w
                inside = (au_w >= eps) & (bv_w >= eps) & (cw_w >= eps)
                if inside.any():
                    ir, ic = np.nonzero(inside)
                    pts = (
                        au_w[ir, ic, None] * V[f0[t]]
                        + bv_w[ir, ic, None] * V[f1[t]]
                        + cw_w[ir, ic, None] * V[f2[t]]
                    )
                    good_z = np.isfinite(pts).all(axis=-1) & (pts[:, 2] > 0)
                    if good_z.any():
                        out[rr_g[ir[good_z]], cc_g[ic[good_z]]] = pts[good_z].astype(np.float32)
                        ok[rr_g[ir[good_z]], cc_g[ic[good_z]]] = True

    return out, ok


def interpolate_on_lattice(
    U: np.ndarray, F: np.ndarray, V: np.ndarray, Q: np.ndarray, k: int = 16
) -> tuple[np.ndarray, np.ndarray, str]:
    """Interpolate vertex attributes V (n, d) at arbitrary query UV points Q (q, 2)."""
    try:
        tri = Triangulation(U[:, 0], U[:, 1], F)
        vals = []
        for c in range(V.shape[1]):
            interp = LinearTriInterpolator(tri, V[:, c])
            vals.append(np.ma.filled(interp(Q[:, 0], Q[:, 1]), np.nan))
        out = np.stack(vals, axis=-1)
        return out, np.all(np.isfinite(out), axis=-1), "matplotlib"
    except (RuntimeError, ValueError):
        pass
    cent = U[F].mean(axis=1)
    tree = cKDTree(cent)
    kk = min(k, len(F))
    _, idx = tree.query(Q, k=kk)
    idx = np.atleast_2d(idx)
    if idx.shape[0] != len(Q):
        idx = idx.T
    out = np.full((len(Q), V.shape[1]), np.nan)
    found = np.zeros(len(Q), dtype=bool)
    eps = -1e-7
    for j in range(idx.shape[1]):
        todo = ~found
        if not todo.any():
            break
        f = F[idx[todo, j]]
        Pq = Q[todo]
        a, b, c = _barycentric(Pq, U[f[:, 0]], U[f[:, 1]], U[f[:, 2]])
        inside = (a >= eps) & (b >= eps) & (c >= eps)
        if inside.any():
            vals = (
                a[inside, None] * V[f[inside, 0]]
                + b[inside, None] * V[f[inside, 1]]
                + c[inside, None] * V[f[inside, 2]]
            )
            rows = np.nonzero(todo)[0][inside]
            out[rows] = vals
            found[rows] = True
    return out, found, "kdtree"
