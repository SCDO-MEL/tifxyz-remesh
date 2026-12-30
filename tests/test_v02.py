import json
from pathlib import Path

import numpy as np

from conftest import cylinder, flat_stretched, make_surface
from tifxyz_remesh.cli import main
from tifxyz_remesh.io import read_tifxyz, write_tifxyz
from tifxyz_remesh.mesh import arap_parameterize, build_triangulation
from tifxyz_remesh.metrics import grid_metrics, surface_fidelity
from tifxyz_remesh.remesh import remesh_surface
from tifxyz_remesh.sample import interpolate_on_lattice, rasterize_on_lattice


def uniform_plane(rows=40, cols=50, step=20.0):
    jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.stack([step * jj + 100, step * ii + 100, np.full_like(jj, 50.0)], -1).astype(float)


def test_closed_form_2x2_rotation_matches_svd():
    rng = np.random.default_rng(42)
    S = rng.normal(size=(500, 2, 2))
    # SVD reference (proper rotation det = +1)
    P, _, Qt = np.linalg.svd(S)
    R_svd = P @ Qt
    bad = np.linalg.det(R_svd) < 0
    P2 = P.copy()
    P2[bad, :, -1] *= -1
    R_svd = P2 @ Qt

    # Closed-form polar rotation
    p = S[:, 0, 0] + S[:, 1, 1]
    q = S[:, 1, 0] - S[:, 0, 1]
    hyp = np.hypot(p, q)
    c = p / hyp
    s = q / hyp
    R_cf = np.empty_like(S)
    R_cf[:, 0, 0] = c
    R_cf[:, 0, 1] = -s
    R_cf[:, 1, 0] = s
    R_cf[:, 1, 1] = c

    assert np.allclose(R_cf, R_svd, atol=1e-12)


def test_rasterize_matches_interpolate_on_cylinder():
    s = make_surface(cylinder(rows=30, cols=40), scale=(1 / 12.0, 1 / 12.0))
    V, F, UV0 = build_triangulation(s.xyz, s.valid)
    U, _ = arap_parameterize(V, F, UV0 * 12.0, iterations=10)
    step = 12.0
    umin, vmin = float(U[:, 0].min()), float(U[:, 1].min())
    umax, vmax = float(U[:, 0].max()), float(U[:, 1].max())
    cols = int(np.floor((umax - umin) / step)) + 1
    rows = int(np.floor((vmax - vmin) / step)) + 1

    out_r, ok_r = rasterize_on_lattice(U, F, V, umin, vmin, step, rows, cols)

    gu = umin + np.arange(cols) * step
    gv = vmin + np.arange(rows) * step
    GU, GV = np.meshgrid(gu, gv)
    Q = np.stack([GU.ravel(), GV.ravel()], axis=-1)
    out_i, ok_i, _ = interpolate_on_lattice(U, F, V, Q)
    out_i = out_i.reshape(rows, cols, 3)
    ok_i = ok_i.reshape(rows, cols) & (np.nan_to_num(out_i[..., 2], nan=-1.0) > 0)

    both = ok_r & ok_i
    assert both.sum() > 0.99 * ok_i.sum()
    assert np.allclose(out_r[both], out_i[both], atol=1e-3)


def test_rasterize_handles_giant_triangle():
    # One huge triangle spanning 100x100 lattice cells (> 4096)
    U = np.array([[0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0]])
    F = np.array([[0, 1, 2]])
    V = np.array([[0.0, 0.0, 50.0], [1000.0, 0.0, 50.0], [0.0, 1000.0, 50.0]])
    out, ok = rasterize_on_lattice(U, F, V, 0.0, 0.0, 10.0, 101, 101)
    # Triangle covers roughly half of the 101x101 lattice
    assert ok.sum() > 5000
    assert np.allclose(out[ok, 2], 50.0, atol=1e-4)


def test_v02_remesh_float32_and_fidelity():
    s = make_surface(flat_stretched())
    res = remesh_surface(s, step=20.0)
    assert res.xyz.dtype == np.float32
    assert res.info["sampler"] == ["rasterize"]
    gm = grid_metrics(res.xyz, res.valid, 20.0)
    assert gm["within_10pct"] > 0.99
    fid = surface_fidelity(s.xyz, s.valid, res.xyz, res.valid, 30.0)
    assert fid["out_to_src_max"] < 1e-3


def test_cli_batch_skip_and_summary(tmp_path, capsys):
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    summary_path = tmp_path / "summary.json"
    in_dir.mkdir()

    s_uni = make_surface(uniform_plane())
    s_dist = make_surface(flat_stretched())
    write_tifxyz(in_dir / "seg_uniform", s_uni.xyz, s_uni.valid, s_uni.scale, s_uni.meta)
    write_tifxyz(in_dir / "seg_distorted", s_dist.xyz, s_dist.valid, s_dist.scale, s_dist.meta)

    rc = main([
        "batch",
        str(in_dir),
        str(out_dir),
        "--skip-if-uniform",
        "--summary-json",
        str(summary_path),
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["total"] == 2
    assert rep["succeeded"] == 1
    assert rep["skipped"] == 1
    assert rep["failed"] == 0
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text())
    assert saved["total"] == 2
    by_name = {it["name"]: it for it in saved["items"]}
    assert by_name["seg_uniform"]["status"] == "skipped"
    assert by_name["seg_distorted"]["status"] == "ok"

    # Both outputs are readable valid tifxyz
    out_dist = read_tifxyz(out_dir / "seg_distorted")
    assert grid_metrics(out_dist.xyz, out_dist.valid, 20.0)["within_10pct"] > 0.99


def test_cli_batch_graceful_error_and_fail_fast(tmp_path, capsys):
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()

    # Corrupt segment (invalid TIFF bytes) + valid segment
    bad_dir = in_dir / "01_bad"
    bad_dir.mkdir()
    for fn in ("x.tif", "y.tif", "z.tif"):
        (bad_dir / fn).write_bytes(b"not a tiff")
    s_good = make_surface(flat_stretched())
    write_tifxyz(in_dir / "02_good", s_good.xyz, s_good.valid, s_good.scale, s_good.meta)

    rc = main(["batch", str(in_dir), str(out_dir)])
    assert rc == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["total"] == 2
    assert rep["succeeded"] == 1
    assert rep["failed"] == 1
    assert (out_dir / "02_good" / "x.tif").is_file()

    # With --fail-fast, stops after 01_bad
    out_dir2 = tmp_path / "outputs2"
    rc2 = main(["batch", str(in_dir), str(out_dir2), "--fail-fast"])
    assert rc2 == 1
    rep2 = json.loads(capsys.readouterr().out)
    assert len(rep2["items"]) == 1
    assert rep2["failed"] == 1
    assert not (out_dir2 / "02_good").exists()


def test_cli_batch_recursive(tmp_path, capsys):
    in_dir = tmp_path / "tree"
    out_dir = tmp_path / "out_tree"
    s = make_surface(flat_stretched())
    write_tifxyz(in_dir / "scrollA" / "seg1", s.xyz, s.valid, s.scale, s.meta)
    write_tifxyz(in_dir / "scrollB" / "seg2", s.xyz, s.valid, s.scale, s.meta)

    rc = main(["batch", str(in_dir), str(out_dir), "--recursive"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["total"] == 2
    assert rep["succeeded"] == 2
    assert (out_dir / "scrollA" / "seg1" / "x.tif").is_file()
    assert (out_dir / "scrollB" / "seg2" / "x.tif").is_file()
