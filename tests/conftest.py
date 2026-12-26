import numpy as np
import pytest

from tifxyz_remesh.io import TifxyzSurface, write_tifxyz


def make_surface(xyz: np.ndarray, valid: np.ndarray | None = None, scale=(0.05, 0.05)) -> TifxyzSurface:
    if valid is None:
        valid = np.ones(xyz.shape[:2], dtype=bool)
    xyz = np.where(valid[..., None], xyz, -1.0)
    return TifxyzSurface(xyz=xyz.astype(np.float64), valid=valid, scale=scale, meta={"format": "tifxyz", "scale": list(scale), "uuid": "synthetic"})


def flat_stretched(rows=50, cols=70, su=30.0, sv=15.0, rot_deg=20.0, shear=0.0):
    jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
    u = su * jj + shear * ii
    v = sv * ii
    th = np.deg2rad(rot_deg)
    x = u * np.cos(th) - v * np.sin(th) + 200
    y = u * np.sin(th) + v * np.cos(th) + 200
    z = np.full_like(x, 80.0)
    return np.stack([x, y, z], -1)


def cylinder(rows=90, cols=160, radius=1000.0):
    """Cylinder with non-uniform angular sampling and shear between rows and columns."""
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    theta = 0.012 * jj + 0.004 * np.sin(jj / 15.0) + 0.003 * ii / 10.0
    z = 15.0 * ii + 0.25 * jj + 500.0
    x = radius * np.cos(theta) + 1500.0
    y = radius * np.sin(theta) + 1500.0
    return np.stack([x, y, z], -1)


def spiral(rows=80, cols=220):
    """Scroll-like spiral sheet r = r0 + pitch * theta / 2pi, non-uniform sampling."""
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    theta = 0.02 * jj + 0.006 * np.sin(jj / 20.0)
    rr = 300.0 + 60.0 * theta
    x = rr * np.cos(theta) + 2000.0
    y = rr * np.sin(theta) + 2000.0
    z = 18.0 * ii + 0.2 * jj + 400.0
    return np.stack([x, y, z], -1)
