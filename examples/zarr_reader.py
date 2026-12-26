"""Minimal reader for public uncompressed Zarr v2 OME-Zarr pyramids over HTTP.

Only the 128^3 chunks that contain requested sample points are downloaded. Chunks are
cached in memory for the lifetime of the reader, never written to disk.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


class OmeZarrLevel:
    def __init__(self, volume_path: str, level: int = 0):
        self.url = f"{BASE}/{volume_path.strip('/')}/{level}"
        meta = json.loads(_get(self.url + "/.zarray"))
        if meta["zarr_format"] != 2 or meta["compressor"] is not None or meta["dtype"] != "|u1":
            raise ValueError(f"unsupported zarr array: {meta}")
        self.shape = tuple(meta["shape"])  # z, y, x
        self.chunks = tuple(meta["chunks"])
        self.sep = meta.get("dimension_separator", ".")
        self._cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.bytes_downloaded = 0

    def _chunk(self, idx: tuple[int, int, int]) -> np.ndarray:
        if idx in self._cache:
            return self._cache[idx]
        name = self.sep.join(str(i) for i in idx)
        try:
            buf = _get(f"{self.url}/{name}")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                buf = b""
            else:
                raise
        self.bytes_downloaded += len(buf)
        if len(buf) != int(np.prod(self.chunks)):
            arr = np.zeros(self.chunks, np.uint8)
        else:
            arr = np.frombuffer(buf, np.uint8).reshape(self.chunks)
        self._cache[idx] = arr
        return arr

    def prefetch(self, pts_zyx: np.ndarray) -> None:
        c = np.array(self.chunks)
        idx = np.floor(pts_zyx / c).astype(int)
        need = sorted({tuple(int(v) for v in i) for i in idx if np.all(i >= 0)} - set(self._cache))
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(self._chunk, need))

    def sample(self, pts_xyz: np.ndarray, level_scale: float = 1.0) -> np.ndarray:
        """Trilinear samples at (x, y, z) level-0 coordinates, divided by level_scale."""
        p = np.asarray(pts_xyz, float)[:, ::-1] / level_scale  # z, y, x
        i0 = np.floor(p).astype(int)
        f = p - i0
        offsets = [(dz, dy, dx) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
        corners = [i0 + list(o) for o in offsets]
        self.prefetch(np.concatenate(corners, axis=0))
        out = np.zeros(len(p))
        c = np.array(self.chunks)
        shp = np.array(self.shape)
        for k, (dz, dy, dx) in enumerate(offsets):
            ii = corners[k]
            w = (f[:, 0] if dz else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dx else 1 - f[:, 2])
            ok = np.all((ii >= 0) & (ii < shp), axis=1)
            vals = np.zeros(len(p))
            ci = ii // c
            loc = ii - ci * c
            groups: dict[tuple[int, int, int], list[int]] = {}
            for n in np.nonzero(ok)[0]:
                groups.setdefault(tuple(int(v) for v in ci[n]), []).append(int(n))
            for key, rows in groups.items():
                rr = np.asarray(rows)
                ch = self._chunk(key)
                vals[rr] = ch[loc[rr, 0], loc[rr, 1], loc[rr, 2]]
            out += w * vals
        return out
