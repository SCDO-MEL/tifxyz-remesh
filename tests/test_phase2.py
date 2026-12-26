import inspect
import json

import numpy as np

from conftest import cylinder, flat_stretched, make_surface
from tifxyz_remesh.cli import main
from tifxyz_remesh.io import read_tifxyz, write_tifxyz
from tifxyz_remesh.metrics import distance_to_surface, surface_fidelity
from tifxyz_remesh.remesh import is_uniform, remesh_surface


def uniform_plane(rows=60, cols=80, step=20.0):
    jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.stack([step * jj + 100, step * ii + 100, np.full_like(jj, 50.0)], -1).astype(float)


def test_fidelity_default_k_is_64():
    assert inspect.signature(distance_to_surface).parameters["k"].default == 64


def test_fidelity_k64_on_surface():
    s = make_surface(cylinder(), scale=(1 / 12.0, 1 / 12.0))
    r = remesh_surface(s, step=12.0)
    f = surface_fidelity(s.xyz, s.valid, r.xyz, r.valid, 18.0)
    assert f["out_to_src_max"] < 1e-3


def test_skip_if_uniform_preserves_input():
    s = make_surface(uniform_plane())
    ok, m = is_uniform(s, 20.0)
    assert ok and m["within_10pct"] > 0.98
    r = remesh_surface(s, step=20.0, skip_if_uniform=True)
    assert r.info["skipped"] is True
    assert r.xyz.shape == s.xyz.shape
    assert np.array_equal(r.valid, s.valid)
    assert np.allclose(r.xyz[s.valid], s.xyz[s.valid])
    assert r.scale == s.scale


def test_skip_if_uniform_still_remeshes_distorted():
    s = make_surface(flat_stretched())
    ok, _ = is_uniform(s, 20.0)
    assert not ok
    r = remesh_surface(s, step=20.0, skip_if_uniform=True)
    assert r.info["skipped"] is False
    assert r.scale == (0.05, 0.05)


def test_cli_skip_if_uniform(tmp_path, capsys):
    s = make_surface(uniform_plane())
    write_tifxyz(tmp_path / "in.tifxyz", s.xyz, s.valid, s.scale, s.meta)
    assert main(["remesh", str(tmp_path / "in.tifxyz"), str(tmp_path / "out.tifxyz"), "--skip-if-uniform"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["skipped"] is True
    back = read_tifxyz(tmp_path / "out.tifxyz")
    assert back.shape == s.shape
    assert np.allclose(back.xyz[back.valid], s.xyz[s.valid], atol=1e-3)
