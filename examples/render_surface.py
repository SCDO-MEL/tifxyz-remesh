"""Render CT surface patches of tifxyz meshes from public OME-Zarr volumes.

For a chosen 3D anchor, each mesh is sampled on its own grid around the vertex nearest
the anchor. Grid coordinates are upsampled so that one output pixel is about one
volume voxel, then the CT is sampled on the surface and at +/-1 and +/-2 voxels along
the local normal (maximum projection). Only chunks touched by those samples are read.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


def grid_normals(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    p = np.where(valid[..., None], xyz, np.nan)
    du = np.full_like(p, np.nan)
    dv = np.full_like(p, np.nan)
    du[:, 1:-1] = p[:, 2:] - p[:, :-2]
    dv[1:-1] = p[2:] - p[:-2]
    # fall back to one-sided differences where a neighbour is missing
    du[:, 1:] = np.where(np.isnan(du[:, 1:]), p[:, 1:] - p[:, :-1], du[:, 1:])
    dv[1:] = np.where(np.isnan(dv[1:]), p[1:] - p[:-1], dv[1:])
    n = np.cross(du, dv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-9)
    return np.nan_to_num(n)


def render_patch(surface, anchor_xyz, volume, size_vox: int = 512, level: int = 0, offsets=(-2, -1, 0, 1, 2)):
    xyz, valid = surface.xyz, surface.valid
    pts = xyz[valid]
    idx = np.flatnonzero(valid.ravel())
    j = np.argmin(np.linalg.norm(pts - anchor_xyz, axis=1))
    r0, c0 = np.unravel_index(idx[j], valid.shape)
    step = float(np.sqrt(surface.step[0] * surface.step[1]))
    half = int(np.ceil(size_vox / step / 2)) + 2
    r1, r2 = max(r0 - half, 0), min(r0 + half + 1, valid.shape[0])
    c1, c2 = max(c0 - half, 0), min(c0 + half + 1, valid.shape[1])
    sub = xyz[r1:r2, c1:c2]
    sv = valid[r1:r2, c1:c2]
    nrm = grid_normals(xyz, valid)[r1:r2, c1:c2]
    # upsample so one pixel ~ one voxel
    up = max(step, 1.0)
    H = int((sub.shape[0] - 1) * up) + 1
    W = int((sub.shape[1] - 1) * up) + 1
    gr = np.linspace(0, sub.shape[0] - 1, H)
    gc = np.linspace(0, sub.shape[1] - 1, W)
    GR, GC = np.meshgrid(gr, gc, indexing="ij")
    filled = np.where(sv[..., None], sub, 0.0)
    P = np.stack([map_coordinates(filled[..., k], [GR, GC], order=1, mode="nearest") for k in range(3)], -1)
    Nn = np.stack([map_coordinates(nrm[..., k], [GR, GC], order=1, mode="nearest") for k in range(3)], -1)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
    # validity: all four surrounding vertices valid
    vm = sv.astype(float)
    V = map_coordinates(vm, [GR, GC], order=1, mode="nearest") > 0.999
    img = np.zeros(P.shape[:2])
    scale = float(2 ** level)
    for off in offsets:
        Q = (P + off * Nn).reshape(-1, 3)
        img = np.maximum(img, volume.sample(Q, scale).reshape(P.shape[:2]))
    img[~V] = np.nan
    # centre crop to size_vox
    cr, cc = int(round((r0 - r1) * up)), int(round((c0 - c1) * up))
    h = size_vox // 2
    a0, a1 = max(cr - h, 0), min(cr + h, img.shape[0])
    b0, b1 = max(cc - h, 0), min(cc + h, img.shape[1])
    return img[a0:a1, b0:b1], (int(r0), int(c0)), float(np.linalg.norm(xyz[r0, c0] - anchor_xyz))
