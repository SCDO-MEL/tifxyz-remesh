import json

from conftest import cylinder, make_surface
from tifxyz_remesh.cli import main
from tifxyz_remesh.io import write_tifxyz


def test_cli_remesh_and_compare(tmp_path, capsys):
    s = make_surface(cylinder(), scale=(1 / 12.0, 1 / 12.0))
    write_tifxyz(tmp_path / "in.tifxyz", s.xyz, s.valid, s.scale, s.meta)
    assert main(["remesh", str(tmp_path / "in.tifxyz"), str(tmp_path / "out.tifxyz"), "--step", "12", "--report"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["after"]["within_5pct"] > 0.95
    assert main(["compare", str(tmp_path / "in.tifxyz"), str(tmp_path / "out.tifxyz")]) == 0
    cmp = json.loads(capsys.readouterr().out)
    assert cmp["after"]["within_10pct"] >= cmp["before"]["within_10pct"]
    assert main(["metrics", str(tmp_path / "out.tifxyz")]) == 0
