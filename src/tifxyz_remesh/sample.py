"""Locate lattice points in a UV triangulation and interpolate 3D positions.

Uses matplotlib's trapezoid-map finder when the UV triangulation is valid. Real
surfaces can produce a few flipped or overlapping UV triangles (e.g. at torn
boundaries), which matplotlib rejects; in that case a KD-tree candidate search with
explicit barycentric tests is used instead.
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


def interpolate_on_lattice(
    U: np.ndarray, F: np.ndarray, V: np.ndarray, Q: np.ndarray, k: int = 16
) -> tuple[np.ndarray, np.ndarray, str]:
    """Interpolate vertex attributes ``V`` (n, d) at query UV points ``Q`` (q, 2).

    Returns ``(values, inside, method)``; values are NaN outside the triangulation.
    """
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
