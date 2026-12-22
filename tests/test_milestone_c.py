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


def test_measurement_references():
    import numpy as np
    from max_layout.compiler import measurements
    env = {"np": np}
    exec(measurements.RING, env)
    wl = np.linspace(1309, 1311, 2001)
    power = 1 - .5 / (1 + (((wl-1310+.305) % .61 - .305)/.025)**2)
    metrics = env["ring_metrics"](wl, power, 1310, 9400, 640000)
    assert metrics == pytest.approx(dict(loaded_q=26200, resonance_nm=1310, fsr_nm=.61), rel=.015)
    for x, y, duration in [(wl, power, 10000), (wl[::100], power[::100], 640000),
                           (wl, 1+.001*np.sin(400*wl), 640000), (wl, np.ones_like(wl), 640000)]:
        assert all(v is None for v in env["ring_metrics"](x, y, 1310, 9400, duration).values())
    env.update(INPUT_SPEC={"report": ["Z0_ohm", "loss_db_per_cm"]},
               SETTINGS={"target_frequency_ghz": 2},
               RF_RESULT_ARRAYS=dict(frequency_hz=[1e9,2e9], Z0_ohm=[10,50+1j], loss_db_per_cm=[0,.2]))
    exec(measurements.RF, env)
    assert env["report"]["Z0_ohm"] == {"real": 50, "imag": 1}
    assert env["report"]["loss_db_per_cm"] == pytest.approx(.2)


def test_modal_reference():
    import numpy as np
    from max_layout.compiler import measurements
    class Solver:
        def getresult(self, path, name):
            return {"lambda": np.array([1.32e-6,1.31e-6]), "T_out": [0, -.1 if path.endswith("a") else .8]}
    env = dict(np=np, fdtd=Solver(), INPUT_SPEC={"report": ["transmission","reflection"]},
               PORTS=[dict(order=2, name="b"),dict(order=1, name="a")],
               SETTINGS=dict(wavelength_start_um=1.26,wavelength_stop_um=1.36))
    exec(measurements.OPTICAL, env)
    assert env["report"] == pytest.approx(dict(transmission=.8,reflection=.1,sample_nm=1310))


def test_workload_and_approval(monkeypatch):
    s = example("grating_sweep")
    s["budget"]["max_runs"] = 99
    with pytest.raises(ValueError, match="winner replay"):
        compile_artifacts(s)
    s["budget"]["max_runs"] = 100
    files = compile_artifacts(s)
    work = json.loads(files["workload.json"])
    assert [len(a) for a in work["axes"].values()] == [11, 9]
    assert work["configurations"] == 99 and work["solves"] == 100
    notebook = json.loads(files["experiment.ipynb"])
    first = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    with pytest.raises(RuntimeError, match="declined"):
        exec("".join(first["source"]), {})


def test_adjoint_and_multigpu():
    s = example("grating_adjoint")
    files = compile_artifacts(s)
    assert json.loads(files["workload.json"])["max_iterations"] == 5
    assert "OPT_PORT_LEADS" in files["experiment.ipynb"]
    s = example("grating_sweep")
    s["sweep"] = [dict(parameter="pitch", values=[.7,.8])]
    s["budget"] = dict(max_runs=3, gpu_nodes=2)
    files = compile_artifacts(s)
    assert "MULTIGPU_SETTINGS" in files["experiment.ipynb"]


def test_agent_experiment_and_rf_discovery():
    from max_layout.agent.tools import Design, get_simulation_schema
    d = Design()
    assert "S21" not in get_simulation_schema("rf", "CPW open")["reports"]
    assert "loaded_q" in d.get_component_capabilities("Ring + feedline")["reports"]
    assert d.validate_spec(example("cpw_fde"))["valid"]
    assert d.check_compiler_support(1)["preview"]["solver"] == "fde"
    assert d.validate_spec(example("grating_adjoint"))["valid"]
    assert d.check_compiler_support(2)["preview"]["workload"]["max_iterations"] == 5


def test_monitor_and_rf_presets():
    s = example("straight_fdtd")
    s["objects"] = [dict(kind="FDTD port", port=name) for name in ("left", "right")]
    s["objects"].append(dict(kind="Power monitor", position=dict(x=20,y=0)))
    assert len(compile_payload(s)["MONITORS"]) == 1
    s["objects"][-1]["position"]["y"] = 5000
    with pytest.raises(ValueError, match="outside"):
        compile_payload(s)
    s = rf_spec("CPW")
    s["simulation"].update(frequency_stop_ghz=10, rf_stack_preset="Fused-silica CPW")
    project = json.loads(compile_artifacts(s)["project.json"])
    cfg = project["components"][0]["lumerical_rf_export_settings"]
    from max_layout.rf_defaults import default_rf_stack
    assert cfg["material_stack"] == default_rf_stack("Fused-silica CPW")
    assert cfg["target_frequency_ghz"] == 5.5


def test_scripted_compiler_benchmark(tmp_path):
    path = tmp_path / "scores.jsonl"
    subprocess.run([sys.executable, str(EXAMPLES.parent / "scripts/evaluate_agent.py"),
                    "--scripted", "--output", str(path)], check=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 9 and all(r["passed"] and r["mode"] == "scripted" for r in rows)
    assert all(r["geometry_parity"] for r in rows if r["outcome"] == "review")
    assert all(r["licensed_project"] is None and r["measured_accuracy"] is None for r in rows)


@pytest.mark.parametrize("kind", ["CPW", "CPW bend"])
@pytest.mark.skipif(__import__("os").getenv("MAX_LAYOUT_LICENSED_BUILD") != "1",
                    reason="Requires explicit opt-in to licensed CAD")
def test_rf_licensed_reopen(kind, tmp_path):
    import lumapi
    files = compile_artifacts(rf_spec(kind))
    (tmp_path / "design.py").write_text(files["design.py"])
    subprocess.run([sys.executable, "design.py"], cwd=tmp_path, check=True)
    project, = tmp_path.glob("design-*/fsp/*inspection.*")
    factory = lumapi.MODE if kind == "CPW" else lumapi.FDTD
    owner = factory(hide=True)
    try:
        owner.load(str(project))
        assert owner.getnamednumber("FDE" if kind == "CPW" else "FDTD") == 1
    finally:
        owner.close()


@pytest.mark.parametrize("kind", ["CPW", "CPW bend"])
def test_rf_solve_report_with_synthetic_data(kind, tmp_path):
    spec = rf_spec(kind)
    spec["report"] = ["Z0_ohm"] if kind == "CPW" else ["S11_power", "S21_power"]
    (tmp_path / "design.py").write_text(compile_artifacts(spec)["design.py"])
    (tmp_path / "lumapi.py").write_text("""
from pathlib import Path
class CAD:
    def __init__(self, **kwargs): self.calls = 0
    def save(self, filename): Path(filename).write_text("fixture")
    def getdata(self, mode, key):
        return {"Z0": 50+2j, "neff": 2, "ng": 2.1, "loss": 0.1}[key]
    def getresult(self, *args):
        if args[-1] == "status": return 2
        self.calls += 1
        return dict(a=2 if self.calls == 1 else 1, b=0.2, f=[1e9,34e9,67e9])
    def __getattr__(self, name): return lambda *args: 1
MODE = FDTD = CAD
""")
    subprocess.run([sys.executable, "design.py", "--run"], cwd=tmp_path, check=True)
    report = json.loads(next(tmp_path.glob("design-*/report.json")).read_text())
    assert report["status"] == "solved"
    if kind == "CPW":
        assert report["Z0_ohm"] == dict(real=50, imag=2)
    else:
        assert report["S11_power"] == pytest.approx(.01)
        assert report["S21_power"] == pytest.approx(.25)


@pytest.mark.parametrize("kind", ["CPW bend", "Tapered CPW", "Symmetric CPW taper",
                                  "CPW open", "CPW short", "Segmented electrode"])
def test_rf_facet_extensions_and_cost(kind):
    from max_layout.compiler.importer import import_spec
    from max_layout.compiler.rf import prepare_rf
    _, payload = prepare_rf(import_spec(rf_spec(kind)))
    leads = [g for g in payload["GEOMETRY"] if g["name"].endswith("_lead")]
    assert len(leads) == (3 if kind in ("CPW open", "CPW short") else 6)
    x0, _, x1, y1 = payload["BOUNDING_BOX_UM"]
    for g in leads:
        vertices = g["vertices_um"]
        if "_source_" in g["name"]:
            assert min(x for x,y in vertices) < x0 - 1119
        elif kind == "CPW bend":
            assert max(y for x,y in vertices) > y1 + 1119
        else:
            assert max(x for x,y in vertices) > x1 + 1119
    if kind == "CPW bend":
        source, receiver = payload["RF_MODE_PORTS"]
        assert source["center_um"][1] == pytest.approx(0)
        assert receiver["center_um"][0] == pytest.approx(500)
        assert any("109,290,104" in w and "3,444,354" in w for w in payload["EXPORT_WARNINGS"])


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotated_rf_axes_match(angle):
    from max_layout.compiler.importer import import_spec
    from max_layout.compiler.rf import prepare_rf
    for kind in ("CPW", "CPW bend"):
        spec = rf_spec(kind)
        spec["components"][0]["orientation_deg"] = angle
        _, payload = prepare_rf(import_spec(spec))
        ln = next(row for row in payload["MATERIAL_STACK"] if row.get("anisotropic"))
        axes = "xyz" if kind == "CPW" else "yzx"
        values = [ln["relative_permittivity_" + a] for a in axes]
        assert values == ([27.9,44.3,44.3] if angle % 180 == 0 else [44.3,44.3,27.9])


@pytest.mark.parametrize("fill", [.05, .95])
def test_grating_feature_limit(fill):
    s = example("grating_sweep")
    s["sweep"] = [dict(parameter="pitch", values=[.6,.7]),
                  dict(parameter="fill_factor", values=[fill,.5])]
    with pytest.raises(ValueError, match="minimum feature"):
        compile_artifacts(s)
