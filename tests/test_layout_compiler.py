"""Offline coverage and GDS parity for the headless layout adapter."""
import json
from pathlib import Path
import subprocess
import sys

import gdstk
import pytest

from max_layout.gds.build import resolve_and_build
from max_layout.simulation_components import ComponentFactory
from max_layout.spec_compiler import compile_artifacts
from max_layout.spec_validation import SpecValidator

ROOT = Path(__file__).resolve().parents[1]
KINDS = [name for name, entry in SpecValidator().entries.items() if entry["capabilities"]["gds"]]


@pytest.mark.parametrize("kind", KINDS)
def test_catalog_layout_readback(kind, tmp_path):
    item = {"kind": kind}
    if kind == "Boolean geometry":
        item["params"] = {"polygons": [[[0, 0], [4, 0], [4, 3]]]}
    spec = dict(spec_version=1, components=[item])
    result = compile_artifacts(spec)
    assert set(result) == {"layout.gds", "layout.py", "manifest.json"}
    manifest = json.loads(result["manifest.json"])
    assert manifest["components"][0]["kind"] == kind
    path = tmp_path / "layout.gds"
    path.write_bytes(result["layout.gds"])
    library = gdstk.read_gds(str(path))
    assert library.unit == 1e-6 and library.precision == 1e-9
    assert len(library.cells) == 1 and library.cells[0].name == "TOP"
    assert len(library.cells[0].polygons) == manifest["polygon_count"] > 0
    assert manifest["layer_datatypes"] and manifest["bounding_box_um"]


def geometry(path):
    library = gdstk.read_gds(str(path))
    return [(p.layer, p.datatype, p.points.tolist()) for p in library.cells[0].polygons]


def test_connected_layout_cli_matches_editor_and_standalone(tmp_path):
    example = ROOT / "examples/connected_layout.json"
    spec = json.loads(example.read_text())
    guide, turn = spec["components"]
    guide["orientation_deg"] = 90
    turn["mirrored"] = True
    spec_file = tmp_path / "input.json"
    spec_file.write_text(json.dumps(spec))
    factory = ComponentFactory()
    a = factory.make_component("Straight", 10, 20)
    a["params"].update(length=200, width=1.2)
    a["orientation_deg"] = 90
    b = factory.make_component("Euler bend", 0, 0)
    b["params"].update(width=1.2, bend_angle_deg=90)
    b.update(mirrored=True, attachment=dict(target_uid=a["uid"], own_port="start", target_port="right"))
    expected = tmp_path / "app.gds"
    resolve_and_build([a, b]).write_gds(str(expected))
    out = tmp_path / "result"
    cmd = [sys.executable, str(ROOT / "scripts/compile_spec.py"), str(spec_file), "--output-dir", str(out)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    assert json.loads((out / "design.json").read_text()) == spec
    assert geometry(out / "layout.gds") == geometry(expected)
    subprocess.run([sys.executable, "-I", str(out / "layout.py")], check=True, cwd=tmp_path)
    assert geometry(out / "generated_layout.gds") == geometry(expected)
    assert subprocess.run(cmd, cwd=tmp_path).returncode != 0
    assert geometry(out / "layout.gds") == geometry(expected)


@pytest.mark.parametrize("kind,params,reason", [
    ("Boolean geometry", {}, "polygons"),
    ("Boolean geometry", {"polygons": [[[1], [0], [2]]]}, "polygons"),
    ("Photonic crystal", {"columns": 5000, "rows": 5000}, "hole"),
    ("Euler bend", {"tolerance": 1e-12}, "tolerance"),
    ("GC-SOI", {"pitch": 1e-9}, "tooth"),
])
def test_no_unbounded_or_empty_geometry(kind, params, reason):
    with pytest.raises(ValueError, match=reason):
        compile_artifacts(dict(spec_version=1, components=[dict(kind=kind, params=params)]))


def test_layout_worker_timeout(monkeypatch):
    from max_layout.compiler import layout
    monkeypatch.setattr(layout, "TIMEOUT_SECONDS", .00001)
    with pytest.raises(ValueError, match="complexity"):
        compile_artifacts(dict(spec_version=1, components=[dict(kind="Straight")]))
