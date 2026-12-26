"""Reader and writer for the VC3D / vesuvius ``tifxyz`` surface format.

Format reference: ``ScrollPrize/villa`` ``lasagna/tifxyz_format.md``.

* A tifxyz is a directory with ``x.tif``, ``y.tif``, ``z.tif`` (single-channel,
  identical shape) and ``meta.json`` (``format == "tifxyz"``, ``scale == [sx, sy]``).
* ``scale`` is the grid density in cells per voxel; the nominal vertex spacing is
  ``1 / scale``.
* A vertex is invalid when ``z <= 0`` (loaders set it to ``(-1, -1, -1)``).
* Optional ``mask.tif``: channel 0, values ``< 255`` invalidate. The mask may be an
  integer multiple of the grid resolution; any invalid mask pixel invalidates its vertex.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

__all__ = ["TifxyzSurface", "read_tifxyz", "write_tifxyz"]


@dataclass
class TifxyzSurface:
    """A tifxyz quad grid.

    Attributes
    ----------
    xyz: float64 array ``(rows, cols, 3)``; invalid vertices are ``(-1, -1, -1)``.
    valid: bool array ``(rows, cols)``.
    scale: ``(sx, sy)`` cells per voxel, ``sx`` along columns, ``sy`` along rows.
    meta: full ``meta.json`` contents.
    """

    xyz: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float]
    meta: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.xyz.shape[:2]

    @property
    def step(self) -> tuple[float, float]:
        """Nominal spacing in voxels (along columns, along rows)."""
        return (1.0 / self.scale[0], 1.0 / self.scale[1])


def _mask_channel0(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return mask
    if mask.ndim == 3:
        # channel-last (H, W, C) with small C, otherwise channel-first
        if mask.shape[-1] <= 4:
            return mask[..., 0]
        return mask[0]
    raise ValueError(f"unsupported mask.tif shape {mask.shape}")


def _apply_mask(mask: np.ndarray, rows: int, cols: int) -> np.ndarray | None:
    mask = _mask_channel0(np.asarray(mask))
    mh, mw = mask.shape
    if mh % rows or mw % cols:
        return None  # non-integer scaling: ignored by the reference loader
    fy, fx = mh // rows, mw // cols
    keep = mask >= 255
    if fy > 1 or fx > 1:
        keep = keep.reshape(rows, fy, cols, fx).all(axis=(1, 3))
    return keep


def read_tifxyz(path: str | os.PathLike, *, use_mask: bool = True) -> TifxyzSurface:
    """Read a tifxyz directory following the reference loader rules."""
    p = Path(path)
    meta_path = p / "meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    scale = meta.get("scale", [1.0, 1.0])
    if not (isinstance(scale, (list, tuple)) and len(scale) == 2 and all(float(s) > 0 for s in scale)):
        raise ValueError(f"{p}: meta.json scale must be two positive numbers, got {scale!r}")
    chans = []
    for c in "xyz":
        a = tifffile.imread(p / f"{c}.tif")
        if a.ndim != 2:
            raise ValueError(f"{p}/{c}.tif must be single-channel, got shape {a.shape}")
        chans.append(a.astype(np.float64))
    if not (chans[0].shape == chans[1].shape == chans[2].shape):
        raise ValueError(f"{p}: x/y/z shapes differ")
    xyz = np.stack(chans, axis=-1)
    valid = np.all(np.isfinite(xyz), axis=-1) & (xyz[..., 2] > 0)
    mask_path = p / "mask.tif"
    if use_mask and mask_path.exists():
        keep = _apply_mask(tifffile.imread(mask_path), *xyz.shape[:2])
        if keep is not None:
            valid &= keep
    xyz = np.where(valid[..., None], xyz, -1.0)
    return TifxyzSurface(xyz=xyz, valid=valid, scale=(float(scale[0]), float(scale[1])), meta=meta, path=p)


def write_tifxyz(
    path: str | os.PathLike,
    xyz: np.ndarray,
    valid: np.ndarray,
    scale: tuple[float, float],
    meta: dict[str, Any] | None = None,
    *,
    write_mask: bool = True,
    overwrite: bool = False,
    compression: str | None = "lzw",
) -> Path:
    """Write a tifxyz directory (float32 coordinates, ``-1`` sentinel, optional uint8 mask)."""
    p = Path(path)
    if p.exists() and any(p.iterdir()) and not overwrite:
        raise FileExistsError(f"{p} exists and is not empty (use overwrite=True)")
    p.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.all(np.isfinite(xyz), axis=-1) & (xyz[..., 2] > 0)
    out = np.where(valid[..., None], xyz, -1.0).astype(np.float32)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(p / f"{c}.tif", out[..., i], compression=compression)
    if write_mask:
        tifffile.imwrite(p / "mask.tif", np.where(valid, 255, 0).astype(np.uint8), compression=compression)
    m = dict(meta or {})
    m["format"] = "tifxyz"
    m["scale"] = [float(scale[0]), float(scale[1])]
    if valid.any():
        pts = xyz[valid]
        m["bbox"] = [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()]
    (p / "meta.json").write_text(json.dumps(m, indent=2) + "\n")
    return p
