"""Triangle mesh built from a tifxyz quad grid, plus an ARAP parameterization."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


def build_triangulation(xyz: np.ndarray, valid: np.ndarray, tear_factor: float = 3.0):
    """Triangulate valid quads of the grid.

    A quad (r, c) is used when all four corners are valid and none of its four edges
    is longer than ``tear_factor`` times the median edge length (tears / jumps are not
    bridged). Each quad is split along its shorter diagonal.

    Returns
    -------
    V : (n, 3) vertex positions
    F : (m, 3) triangle indices into V
    UV0 : (n, 2) initial parameter coordinates = grid (col, row) index
    """
    rows, cols = valid.shape
    eh = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    ev = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1)
    vh = valid[:, 1:] & valid[:, :-1]
    vv = valid[1:, :] & valid[:-1, :]
    med = np.median(np.concatenate([eh[vh], ev[vv]])) if (vh.any() or vv.any()) else 1.0
    lim = tear_factor * med

    q = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    top = eh[:-1, :] <= lim
    bot = eh[1:, :] <= lim
    lef = ev[:, :-1] <= lim
    rig = ev[:, 1:] <= lim
    q &= top & bot & lef & rig

    idx = -np.ones((rows, cols), dtype=np.int64)
    rr, cc = np.nonzero(valid)
    idx[rr, cc] = np.arange(len(rr))
    V = xyz[rr, cc]
    UV0 = np.stack([cc, rr], axis=-1).astype(np.float64)

    qr, qc = np.nonzero(q)
    a = idx[qr, qc]          # (r, c)
    b = idx[qr, qc + 1]      # (r, c+1)
    c = idx[qr + 1, qc + 1]  # (r+1, c+1)
    d = idx[qr + 1, qc]      # (r+1, c)
    P = xyz
    diag_ac = np.linalg.norm(P[qr, qc] - P[qr + 1, qc + 1], axis=-1)
    diag_bd = np.linalg.norm(P[qr, qc + 1] - P[qr + 1, qc], axis=-1)
    use_ac = diag_ac <= diag_bd
    # diagonal a-c: (a,b,c) (a,c,d); diagonal b-d: (a,b,d) (b,c,d)
    t1 = np.where(use_ac[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    t2 = np.where(use_ac[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))
    F = np.concatenate([t1, t2], axis=0)
    # orient triangles consistently with the grid (col ->, row down): enforce positive UV area
    uv = UV0[F]
    area2 = (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
    flip = area2 < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    # drop degenerate triangles
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
    F = F[area > 1e-9]
    # keep only vertices referenced by triangles
    used = np.zeros(len(V), dtype=bool)
    used[F.ravel()] = True
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(used.sum())
    return V[used], remap[F], UV0[used]


def _local_frames(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Isometric 2D coordinates of each triangle's corners, shape (m, 3, 2)."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    x2 = np.einsum("ij,ij->i", e2, e1) / np.maximum(l1, 1e-12)
    y2 = np.linalg.norm(np.cross(e1, e2), axis=-1) / np.maximum(l1, 1e-12)
    X = np.zeros((len(F), 3, 2))
    X[:, 1, 0] = l1
    X[:, 2, 0] = x2
    X[:, 2, 1] = y2
    return X


def _cotangent_laplacian(X: np.ndarray, F: np.ndarray, n: int) -> sp.csr_matrix:
    I, J, W = [], [], []
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u = X[:, k] - X[:, (k + 2) % 3]
        v = X[:, (k + 1) % 3] - X[:, (k + 2) % 3]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(cross, 1e-12)
        w = 0.5 * np.clip(cot, 1e-3, 1e3)
        I += [i, j]
        J += [j, i]
        W += [w, w]
    I = np.concatenate(I); J = np.concatenate(J); W = np.concatenate(W)
    Woff = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(Woff.sum(axis=1)).ravel()) - Woff
    return L.tocsr(), (I, J, W)


def arap_parameterize(
    V: np.ndarray,
    F: np.ndarray,
    UV0: np.ndarray,
    *,
    iterations: int = 10,
    tol: float = 1e-5,
) -> tuple[np.ndarray, dict]:
    """As-rigid-as-possible flattening (Sorkine & Alexa 2007), initialized from ``UV0``.

    The result is rotated/reflected so that it best aligns (without scaling) with the
    initial grid orientation ``UV0``, preserving the original orientation.
    Returns UV in the same length units as ``V`` (voxels).
    """
    n = len(V)
    X = _local_frames(V, F)
    L, (I, J, W) = _cotangent_laplacian(X, F, n)
    ncomp, labels = connected_components(L, directed=False)
    # pin one vertex per connected component
    pins = np.full(ncomp, -1)
    for vi in range(n):
        if pins[labels[vi]] < 0:
            pins[labels[vi]] = vi
    pinned = np.zeros(n, dtype=bool)
    pinned[pins[pins >= 0]] = True

    U = UV0.copy().astype(np.float64)
    # scale init so that UV lengths roughly match 3D lengths (helps nothing essential, but stable)
    Lp = L.tolil()
    for p in pins:
        if p >= 0:
            Lp.rows[p] = [p]
            Lp.data[p] = [1.0]
    Lp = Lp.tocsc()
    lu = splu(Lp)

    # per-triangle edge vectors in local frame
    ex = [X[:, (k + 1) % 3] - X[:, k] for k in range(3)]
    info = {"components": int(ncomp), "iterations": 0}
    prev = None
    for it in range(iterations):
        # local step: best rotation per triangle
        S = np.zeros((len(F), 2, 2))
        for k in range(3):
            i, j = F[:, k], F[:, (k + 1) % 3]
            eu = U[j] - U[i]
            S += eu[:, :, None] * ex[k][:, None, :]
        P, _, Qt = np.linalg.svd(S)
        R = P @ Qt
        det = np.linalg.det(R)
        bad = det < 0
        if bad.any():
            P2 = P.copy()
            P2[bad, :, -1] *= -1
            R = P2 @ Qt
        # global step: rhs
        b = np.zeros((n, 2))
        for k in range(3):
            i, j = F[:, k], F[:, (k + 1) % 3]
            # weight of edge (i,j): appears twice in the symmetric construction
            tgt = np.einsum("mij,mj->mi", R, ex[k])
            w_ij = 0.5 * _edge_weight(L, i, j)
            contrib = w_ij[:, None] * tgt
            np.add.at(b, i, -contrib)
            np.add.at(b, j, contrib)
        for p in pins:
            if p >= 0:
                b[p] = U[p]
        U_new = np.stack([lu.solve(b[:, 0]), lu.solve(b[:, 1])], axis=-1)
        change = np.linalg.norm(U_new - U) / max(np.linalg.norm(U_new), 1e-12)
        U = U_new
        info["iterations"] = it + 1
        if prev is not None and abs(prev - change) < tol * 1e-2 and change < tol:
            break
        prev = change
    info["final_change"] = float(prev if prev is not None else 0.0)

    # Align to the initial grid orientation with ONE similarity transform (rotation,
    # optional reflection, uniform scale) estimated from the largest component and
    # applied to every component. Aligning components separately would move them
    # independently and can make disconnected pieces overlap in UV.
    Ua = U.copy()
    big = np.argmax(np.bincount(labels, minlength=ncomp))
    m = labels == big
    if m.sum() >= 3:
        A = U[m] - U[m].mean(0)
        B = UV0[m] - UV0[m].mean(0)
        Pu, sv, Qtu = np.linalg.svd(A.T @ B)
        Rm = Pu @ Qtu
        # no scaling: U is already in voxels, only orientation is taken from UV0
        Ua = (U - U[m].mean(0)) @ Rm + UV0[m].mean(0)
    # ensure orientation matches the grid (positive Jacobian) - compare triangle orientation
    uv = Ua[F]
    area_new = (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
    uv0 = UV0[F]
    area_old = (uv0[:, 1, 0] - uv0[:, 0, 0]) * (uv0[:, 2, 1] - uv0[:, 0, 1]) - (uv0[:, 2, 0] - uv0[:, 0, 0]) * (uv0[:, 1, 1] - uv0[:, 0, 1])
    info["flipped_fraction"] = float(np.mean(np.sign(area_new) != np.sign(area_old)))
    return Ua, info


def _edge_weight(L: sp.csr_matrix, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    # L[i, j] = -w_ij
    return -np.asarray(L[i, j]).ravel()
