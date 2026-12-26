import json

import numpy as np
import tifffile

from conftest import flat_stretched, make_surface
from tifxyz_remesh.io import read_tifxyz, write_tifxyz


def test_roundtrip(tmp_path):
    xyz = flat_stretched()
    valid = np.ones(xyz.shape[:2], bool)
    valid[10:15, 20:25] = False
    s = make_surface(xyz, valid)
    write_tifxyz(tmp_path / "a.tifxyz", s.xyz, s.valid, s.scale, s.meta)
    r = read_tifxyz(tmp_path / "a.tifxyz")
    assert r.shape == s.shape
    assert np.array_equal(r.valid, valid)
    assert np.allclose(r.xyz[valid], xyz[valid], atol=1e-3)
    assert np.all(r.xyz[~valid] == -1)
    meta = json.loads((tmp_path / "a.tifxyz" / "meta.json").read_text())
    assert meta["format"] == "tifxyz" and meta["scale"] == [0.05, 0.05]
    assert (tmp_path / "a.tifxyz" / "mask.tif").exists()


def test_z_nonpositive_is_invalid(tmp_path):
    xyz = flat_stretched(rows=10, cols=10)
    s = make_surface(xyz)
    write_tifxyz(tmp_path / "b.tifxyz", s.xyz, s.valid, s.scale, s.meta, write_mask=False)
    z = tifffile.imread(tmp_path / "b.tifxyz" / "z.tif")
    z[3, 3] = 0.0
    z[4, 4] = -1.0
    tifffile.imwrite(tmp_path / "b.tifxyz" / "z.tif", z)
    r = read_tifxyz(tmp_path / "b.tifxyz")
    assert not r.valid[3, 3] and not r.valid[4, 4]
    assert r.valid.sum() == 98


def test_mask_below_255_invalidates(tmp_path):
    xyz = flat_stretched(rows=12, cols=12)
    s = make_surface(xyz)
    write_tifxyz(tmp_path / "c.tifxyz", s.xyz, s.valid, s.scale, s.meta, write_mask=False)
    mask = np.full((12, 12), 255, np.uint8)
    mask[2, 2] = 0
    mask[5, 5] = 128  # format doc: values < 255 invalidate
    tifffile.imwrite(tmp_path / "c.tifxyz" / "mask.tif", mask)
    r = read_tifxyz(tmp_path / "c.tifxyz")
    assert not r.valid[2, 2] and not r.valid[5, 5]
    assert r.valid.sum() == 142
    r2 = read_tifxyz(tmp_path / "c.tifxyz", use_mask=False)
    assert r2.valid.all()


def test_upscaled_mask(tmp_path):
    xyz = flat_stretched(rows=6, cols=6)
    s = make_surface(xyz)
    write_tifxyz(tmp_path / "d.tifxyz", s.xyz, s.valid, s.scale, s.meta, write_mask=False)
    mask = np.full((12, 12), 255, np.uint8)
    mask[4, 5] = 0  # inside vertex (2, 2) block
    tifffile.imwrite(tmp_path / "d.tifxyz" / "mask.tif", mask)
    r = read_tifxyz(tmp_path / "d.tifxyz")
    assert not r.valid[2, 2]
    assert r.valid.sum() == 35
