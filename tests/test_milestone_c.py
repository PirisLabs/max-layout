import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from max_layout.spec_compiler import compile_artifacts, compile_payload

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


@pytest.mark.parametrize("kind", ["Linear edge coupler", "Exponential edge coupler", "Ring + feedline"])
def test_exposed_endpoints(kind):
    s = example("ring_bus")
    s["components"][0].update(kind=kind, params={})
    if "edge" in kind:
        for obj, name in zip(s["objects"], ["tip", "waveguide_end"]):
            obj["port"] = name
    payload = compile_payload(s)
    assert len(payload["PORTS"]) == 2
    assert all(p["parent_component_uid"] == 1 for p in payload["PORTS"])
    s["objects"][1]["port"] = s["objects"][0]["port"]
    with pytest.raises(ValueError, match="duplicate"):
        compile_artifacts(s)


def test_joined_scope():
    s = example("straight_fdtd")
    s["components"] = example("connected_layout")["components"]
    s["simulation"]["target"] = "guide"
    assert [p["parent_port_name"] for p in compile_payload(s)["PORTS"]] == ["left", "end"]
    del s["components"][1]["connect"]
    with pytest.raises(ValueError, match="Disconnected"):
        compile_artifacts(s)


def rf_spec(kind):
    sim = dict(domain="rf", frequency_start_ghz=1, frequency_stop_ghz=67)
    if kind != "CPW":
        sim["rf_port_strategy"] = "component_endpoints"
    return dict(spec_version=1, components=[dict(kind=kind)], simulation=sim)


@pytest.mark.parametrize("kind", ["CPW", "CPW bend", "CPW open", "CPW short", "Tapered CPW",
                                  "Symmetric CPW taper", "Segmented electrode"])
def test_rf_driver(kind, tmp_path):
    from max_layout.lumerical_rf import generate_lumerical_rf_notebook
    from max_layout.compiler.importer import import_spec
    s = rf_spec(kind)
    files = compile_artifacts(s)
    settings = json.loads(files["project.json"])["components"][0]["lumerical_rf_export_settings"]
    assert settings["resource_mode"] == ("CPU" if kind == "CPW" else "GPU")
    notebook, _ = generate_lumerical_rf_notebook(import_spec(s).components, settings)
    cell = next("".join(c["source"]) for c in notebook["cells"] if "PRIMARY_KIND =" in "".join(c["source"]))
    def payload(code):
        return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(code).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    driver = payload(files["design.py"])
    for key, value in payload(cell).items():
        assert driver[key] == value
    (tmp_path / "design.py").write_text(files["design.py"])
    (tmp_path / "lumapi.py").write_text("""
from pathlib import Path
class CAD:
    def __init__(self, **kwargs): pass
    def save(self, filename): Path(filename).write_text("inspection")
    def __getattr__(self, name):
        assert name not in ("run", "findmodes")
        return lambda *args: 1
MODE = FDTD = CAD
""")
    result = subprocess.run([sys.executable, "design.py"], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.glob("design-*/fsp/*inspection." + ("lms" if kind == "CPW" else "fsp")))
