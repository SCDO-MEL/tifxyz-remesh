"""Triangle mesh built from a tifxyz quad grid, plus an ARAP parameterization."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


def build_triangulation(xyz: np.ndarray, valid: np.ndarray, tear_factor: float = 3.0):
    """Triangulate valid quads of the grid.

    A quad (r, c) is used when all four corners are valid and none of its four edges
    is longer than tear_factor times the median edge length (tears / jumps are not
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
    a = idx[qr, qc]
    b = idx[qr, qc + 1]
    c = idx[qr + 1, qc + 1]
    d = idx[qr + 1, qc]
    P = xyz
    diag_ac = np.linalg.norm(P[qr, qc] - P[qr + 1, qc + 1], axis=-1)
    diag_bd = np.linalg.norm(P[qr, qc + 1] - P[qr + 1, qc], axis=-1)
    use_ac = diag_ac <= diag_bd
    t1 = np.where(use_ac[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    t2 = np.where(use_ac[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))
    F = np.concatenate([t1, t2], axis=0)
    uv = UV0[F]
    area2 = (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
    flip = area2 < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
    F = F[area > 1e-9]
    used = np.zeros(len(V), dtype=bool)
    used[F.ravel()] = True
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(used.sum())
    return V[used], remap[F], UV0[used]


def _local_frames(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Isometric 2D coordinates of each triangle corners, shape (m, 3, 2)."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=-1)
    x2 = np.einsum("ij,ij->i", e2, e1) / np.maximum(l1, 1e-12)
    y2 = np.linalg.norm(np.cross(e1, e2), axis=-1) / np.maximum(l1, 1e-12)
    X = np.zeros((len(F), 3, 2), dtype=np.float64)
    X[:, 1, 0] = l1
    X[:, 2, 0] = x2
    X[:, 2, 1] = y2
    return X


def _cotangent_laplacian(X: np.ndarray, F: np.ndarray, n: int):
    I, J, W = [], [], []
    for k in range(3):
        i, j = F[:, k], F[:, (k + 1) % 3]
        u = X[:, k] - X[:, (k + 2) % 3]
        v = X[:, (k + 1) % 3] - X[:, (k + 2) % 3]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(cross, 1e-12)
        w = 0.5 * np.clip(cot, 1e-3, 1e3)
        I += [i, j]
        J += [j, i]
        W += [w, w]
    I = np.concatenate(I)
    J = np.concatenate(J)
    W = np.concatenate(W)
    Woff = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(Woff.sum(axis=1)).ravel()) - Woff
    return L.tocsr(), (I, J, W)


def _pin_rows_csc(L: sp.csr_matrix, pins: np.ndarray) -> sp.csc_matrix:
    """Replace each pinned row p of CSR matrix L with identity row e_p without tolil()."""
    Lp = L.copy().tocsr()
    for p in pins:
        if p >= 0:
            Lp.data[Lp.indptr[p] : Lp.indptr[p + 1]] = 0.0
    Lp.eliminate_zeros()
    valid_pins = pins[pins >= 0]
    if len(valid_pins):
        eye_pins = sp.csr_matrix(
            (np.ones(len(valid_pins), dtype=np.float64), (valid_pins, valid_pins)),
            shape=Lp.shape,
        )
        Lp = Lp + eye_pins
    return Lp.tocsc()


def arap_parameterize(
    V: np.ndarray,
    F: np.ndarray,
    UV0: np.ndarray,
    *,
    iterations: int = 10,
    tol: float = 1e-5,
) -> tuple[np.ndarray, dict]:
    """As-rigid-as-possible flattening (Sorkine & Alexa 2007), initialized from UV0.

    Uses exact closed-form 2x2 polar rotations, precomputed edge weights with
    vectorized np.bincount RHS assembly, in-place CSR pinning, and cached
    SuperLU factorization with diag_pivot_thresh=0.0 (SPD Laplacian).
    """
    n = len(V)
    m = len(F)
    X = _local_frames(V, F)
    L, _ = _cotangent_laplacian(X, F, n)
    ncomp, labels = connected_components(L, directed=False)

    order = np.argsort(labels, kind="stable")
    _, first_idx = np.unique(labels[order], return_index=True)
    pins = order[first_idx]

    f0, f1, f2 = F[:, 0], F[:, 1], F[:, 2]
    edges = ((f0, f1), (f1, f2), (f2, f0))
    w_edges = tuple(0.5 * _edge_weight(L, i, j) for i, j in edges)
    ex = tuple(X[:, (k + 1) % 3] - X[:, k] for k in range(3))
    del X

    Lp = _pin_rows_csc(L, pins)
    del L
    lu = splu(Lp, permc_spec="COLAMD", diag_pivot_thresh=0.0)
    del Lp

    U = UV0.astype(np.float64, copy=True)
    info = {"components": int(ncomp), "iterations": 0}
    prev = None
    b = np.empty((n, 2), dtype=np.float64)

    for it in range(iterations):
        s00 = np.zeros(m, dtype=np.float64)
        s01 = np.zeros(m, dtype=np.float64)
        s10 = np.zeros(m, dtype=np.float64)
        s11 = np.zeros(m, dtype=np.float64)
        u0, u1 = U[:, 0], U[:, 1]
        for k in range(3):
            i, j = edges[k]
            du0 = u0[j] - u0[i]
            du1 = u1[j] - u1[i]
            ex0 = ex[k][:, 0]
            ex1 = ex[k][:, 1]
            s00 += du0 * ex0
            s01 += du0 * ex1
            s10 += du1 * ex0
            s11 += du1 * ex1
        p_ = s00 + s11
        q_ = s10 - s01
        hyp = np.hypot(p_, q_)
        nz = hyp > 1e-15
        safe_hyp = np.where(nz, hyp, 1.0)
        cos_t = np.where(nz, p_ / safe_hyp, 1.0)
        sin_t = np.where(nz, q_ / safe_hyp, 0.0)

        b0 = np.zeros(n, dtype=np.float64)
        b1 = np.zeros(n, dtype=np.float64)
        for k in range(3):
            i, j = edges[k]
            ex0 = ex[k][:, 0]
            ex1 = ex[k][:, 1]
            w_ij = w_edges[k]
            t0 = w_ij * (cos_t * ex0 - sin_t * ex1)
            t1 = w_ij * (sin_t * ex0 + cos_t * ex1)
            b0 += np.bincount(j, weights=t0, minlength=n)
            b0 -= np.bincount(i, weights=t0, minlength=n)
            b1 += np.bincount(j, weights=t1, minlength=n)
            b1 -= np.bincount(i, weights=t1, minlength=n)
        b[:, 0] = b0
        b[:, 1] = b1
        b[pins] = U[pins]

        U_new = lu.solve(b)
        diff_norm = np.linalg.norm(U_new - U)
        new_norm = max(np.linalg.norm(U_new), 1e-12)
        change = diff_norm / new_norm
        U = U_new
        info["iterations"] = it + 1
        if prev is not None and abs(prev - change) < tol * 1e-2 and change < tol:
            break
        prev = change

    del lu, b, w_edges, ex
    info["final_change"] = float(prev if prev is not None else 0.0)

    Ua = U
    big = np.argmax(np.bincount(labels, minlength=ncomp))
    mask = labels == big
    if mask.sum() >= 3:
        mean_u = U[mask].mean(0)
        mean_uv0 = UV0[mask].mean(0)
        A = U[mask] - mean_u
        B = UV0[mask] - mean_uv0
        Pu, _, Qtu = np.linalg.svd(A.T @ B)
        Rm = Pu @ Qtu
        Ua = (U - mean_u) @ Rm + mean_uv0

    area_new = (Ua[f1, 0] - Ua[f0, 0]) * (Ua[f2, 1] - Ua[f0, 1]) - (Ua[f2, 0] - Ua[f0, 0]) * (Ua[f1, 1] - Ua[f0, 1])
    area_old = (UV0[f1, 0] - UV0[f0, 0]) * (UV0[f2, 1] - UV0[f0, 1]) - (UV0[f2, 0] - UV0[f0, 0]) * (UV0[f1, 1] - UV0[f0, 1])
    info["flipped_fraction"] = float(np.mean(np.sign(area_new) != np.sign(area_old)))
    return Ua, info


def _edge_weight(L: sp.csr_matrix, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return -np.asarray(L[i, j]).ravel()
