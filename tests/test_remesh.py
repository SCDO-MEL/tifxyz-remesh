import numpy as np
import pytest

from conftest import cylinder, flat_stretched, make_surface, spiral
from tifxyz_remesh.io import read_tifxyz
from tifxyz_remesh.metrics import grid_metrics, surface_fidelity
from tifxyz_remesh.remesh import choose_step, remesh_directory, remesh_surface


def test_flat_stretched_rotated_becomes_uniform():
    s = make_surface(flat_stretched())
    r = remesh_surface(s, step=20.0)
    before = grid_metrics(s.xyz, s.valid, 20.0)
    after = grid_metrics(r.xyz, r.valid, 20.0)
    assert before["within_10pct"] < 0.1
    assert after["within_5pct"] > 0.95
    assert after["edge_cv"] < 0.05
    assert after["angle_dev_p95_deg"] < 3.0
    # planar surface: output stays on the plane z = 80
    assert np.abs(r.xyz[r.valid][:, 2] - 80.0).max() < 1e-3
    assert r.scale == (0.05, 0.05)


def test_cylinder_nonuniform_shear():
    s = make_surface(cylinder(), scale=(1 / 12.0, 1 / 12.0))
    r = remesh_surface(s, step=12.0)
    before = grid_metrics(s.xyz, s.valid, 12.0)
    after = grid_metrics(r.xyz, r.valid, 12.0)
    assert after["within_5pct"] > 0.95
    assert after["angle_dev_median_deg"] < before["angle_dev_median_deg"]
    # vertices lie on the cylinder (radius 1000) up to chord error of the input triangulation
    rad = np.linalg.norm(r.xyz[r.valid][:, :2] - 1500.0, axis=-1)
    assert np.abs(rad - 1000.0).max() < 0.5
    fid = surface_fidelity(s.xyz, s.valid, r.xyz, r.valid, 18.0)
    assert fid["out_to_src_rms"] < 1e-3


def test_spiral_scroll_like():
    s = make_surface(spiral(), scale=(1 / 18.0, 1 / 18.0))
    r = remesh_surface(s, step=18.0)
    after = grid_metrics(r.xyz, r.valid, 18.0)
    assert after["within_10pct"] > 0.95
    assert after["angle_dev_median_deg"] < 2.0


def test_interior_hole_and_invalid_sentinel_preserved():
    xyz = cylinder()
    valid = np.ones(xyz.shape[:2], bool)
    valid[30:50, 60:90] = False  # interior hole
    valid[:5, :] = False  # boundary band
    s = make_surface(xyz, valid, scale=(1 / 12.0, 1 / 12.0))
    r = remesh_surface(s, step=12.0)
    assert (~r.valid).any(), "hole should remain a hole"
    assert np.all(r.xyz[~r.valid] == -1)
    # output area roughly matches input area: valid count scales with spacing
    assert r.valid.sum() > 0.5 * valid.sum()


def test_orientation_preserved():
    xyz = flat_stretched(rot_deg=0.0)
    s = make_surface(xyz)
    r = remesh_surface(s, step=20.0)
    # +column direction should increase x, +row direction should increase y
    row = r.xyz[r.xyz.shape[0] // 2]
    ok = r.valid[r.valid.shape[0] // 2]
    xs = row[ok][:, 0]
    assert xs[-1] > xs[0]
    col = r.xyz[:, r.xyz.shape[1] // 2]
    okc = r.valid[:, r.valid.shape[1] // 2]
    ys = col[okc][:, 1]
    assert ys[-1] > ys[0]


def test_disconnected_pieces_do_not_overlap():
    xyz = flat_stretched(rows=40, cols=120, su=20.0, sv=20.0, rot_deg=0.0)
    valid = np.ones(xyz.shape[:2], bool)
    valid[:, 55:65] = False  # split into two pieces separated by a gap
    s = make_surface(xyz, valid)
    r = remesh_surface(s, step=20.0)
    assert r.info["components"] == 2
    assert r.info["overlap_lattice_points"] == 0
    m = grid_metrics(r.xyz, r.valid, 20.0)
    assert m["edge_p95_ratio"] < 1.1
    # the gap survives: some column of the output is fully invalid
    assert (~r.valid.any(axis=0)).any()


def test_step_modes():
    s = make_surface(flat_stretched(su=78.0, sv=78.0), scale=(0.05, 0.05))
    assert choose_step(s, None, "declared")[0] == pytest.approx(20.0)
    assert choose_step(s, None, "measured")[0] == pytest.approx(78.0, rel=1e-3)
    step, src = choose_step(s, None, "auto")
    assert step == pytest.approx(78.0, rel=1e-3) and src.startswith("measured")
    assert choose_step(s, 40.0, "auto") == (40.0, "user")
    s2 = make_surface(flat_stretched(su=21.0, sv=19.0))
    assert choose_step(s2, None, "auto")[1] == "declared"


def test_directory_roundtrip_loads(tmp_path):
    s = make_surface(cylinder(), scale=(1 / 12.0, 1 / 12.0))
    from tifxyz_remesh.io import write_tifxyz

    write_tifxyz(tmp_path / "in.tifxyz", s.xyz, s.valid, s.scale, s.meta)
    res = remesh_directory(tmp_path / "in.tifxyz", tmp_path / "out.tifxyz")
    back = read_tifxyz(tmp_path / "out.tifxyz")
    assert back.scale[0] == pytest.approx(1 / res.step)
    assert np.array_equal(back.valid, res.valid)
    assert back.meta["format"] == "tifxyz"
    assert back.meta["uuid"] == "synthetic_remesh"
    assert "bbox" in back.meta
    with pytest.raises(FileExistsError):
        remesh_directory(tmp_path / "in.tifxyz", tmp_path / "out.tifxyz")
