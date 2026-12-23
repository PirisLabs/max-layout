"""Five optical contracts through the prompt CLI, editor and standalone driver.

Only fixed test fixtures receive simulated approval. No provider calls.
Licensed project creation is separate from the offline driver tests.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_agent_evaluation import QUOTES, Replay, finish, validate
from test_compile_spec import FAKE_LUMAPI
from max_layout.spec_compiler import compile_payload

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prompt_to_spec as cli

GUIDES = {
    "straight": ("Straight", {"length": 50, "width": 1.2}, "50 um long, 1.2 um wide"),
    "bend": ("Euler bend", {"radius": 200, "bend_angle_deg": 90, "width": 1.2},
             "90 degrees, 200 um radius, 1.2 um wide"),
    "taper": ("Taper", {"length": 30, "width_start": 1.2, "width_end": 2.5},
              "30 um long, widening from 1.2 um to 2.5 um"),
}


def case(name):
    examples = ROOT / "examples"
    fixture = {"grating": "tfln_grating_coupler", "mmi": "mmi_fdtd"}.get(name, "straight_fdtd")
    spec = json.loads((examples / (fixture + ".json")).read_text(encoding="utf-8"))
    if name == "grating":
        return (examples / "tfln_grating_request.txt").read_text(encoding="utf-8"), spec, QUOTES
    if name == "mmi":
        request = ("Build a default 1x2 MMI without gratings using TFLN MMI (3 um SiO2). "
                   "Report both output powers and total relative to input.")
    else:
        kind, params, dimensions = GUIDES[name]
        spec["components"][0].update(id=name, kind=kind, params=params)
        spec["simulation"]["target"] = name
        spec["report"] = ["transmission", "reflection"]
        request = f"Build a {kind} on TFLN on SiO2, {dimensions}. Report transmission and reflection."
    request += (" Optical FDTD, X-cut, propagation +Y. Sample 1260 to 1360 nm at 101 points. "
                "Use remaining application defaults. Prepare a Python driver without running it.")
    return request, spec, dict(tfln_crystal_cut="X-cut", propagation_direction="+Y")


DEVICES = ["straight", "bend", "taper", "mmi", "grating"]


@pytest.fixture
def exported(request, tmp_path, monkeypatch):
    prompt, expected, quotes = case(request.param)

    class FixtureModel(Replay):
        model, host = "offline", "fixture.invalid"

        def close(self):
            pass

    def fixture_review(info):
        assert info["request"] == prompt
        assert info["proposed_spec"] == expected
        return "approve"

    monkeypatch.setattr(cli, "Piris", lambda: FixtureModel(validate(expected, quotes), *finish(1)))
    monkeypatch.setattr(cli, "review", fixture_review)
    monkeypatch.setattr(cli, "ask", lambda questions: pytest.fail(str(questions)))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    out = tmp_path / request.param
    assert cli.main(["--prompt", prompt, "--verify", "-o", str(out)]) == 0
    saved = json.loads((out / "design.json").read_text(encoding="utf-8"))
    assert saved == expected
    payload = compile_payload(saved)
    assert len(payload["PORTS"]) == (3 if request.param == "mmi" else 2)
    return out, saved, payload


@pytest.mark.parametrize("exported", DEVICES, indirect=True)
def test_offline_optical_pipeline(exported):
    verify_offline_driver(*exported)


def verify_offline_driver(out, spec, payload):
    # Supply a known complex S amplitude and distinguish source from receiver
    # so a port swap cannot pass on equal synthetic spectra.
    mock = "RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI
    mock += """
class OpticalFDTD(FDTD):
    def getresult(self, path, name=None):
        if name == "S" and "fiber" in path:
            return {"lambda": np.linspace(1.26e-6, 1.36e-6, 101), "S": np.full(101, 0.1j)}
        if name == "expansion for port monitor" and path.endswith(("::uid_1_left", "::uid_1_start")):
            return {"lambda": np.linspace(1.26e-6, 1.36e-6, 101), "T_out": np.full(101, -0.02)}
        return super().getresult(path, name)
FDTD = OpticalFDTD
"""
    (out / "_optical_stub.py").write_text(mock)
    (out / "lumapi.py").write_bytes(Path(__file__).with_name("recording_lumapi.py").read_bytes())
    subprocess.run([sys.executable, "design.py"], cwd=out, check=True, timeout=90, stdout=subprocess.DEVNULL)
    build, = out.glob("design-*")
    assert (build / "fsp/inspection_design.fsp").is_file()
    scene = json.loads((build / "fsp/inspection_design.scene.json").read_text())
    check_scene(out.name, payload, scene)
    assert not list(build.glob("solved_on_*")) and not (build / "report.json").exists()
    subprocess.run([sys.executable, "design.py", "--run", "--cpu"], cwd=out, check=True, timeout=90, stdout=subprocess.DEVNULL)
    solved, = set(out.glob("design-*")) - {build}
    assert (solved / "solved_on_CPU").exists()
    check_scene(out.name, payload, json.loads((solved / "before-run.json").read_text()))
    report = json.loads((solved / "report.json").read_text())
    assert report["status"] == "solved"
    assert report["sample_nm"] == pytest.approx(1310)
    kind = spec["components"][0]["kind"]
    if kind == "Grating coupler":
        expected = dict(coupling_efficiency_db=-3.9794, fiber_mode_reflection=.01,
                        bandwidth_1db=23.9923, bandwidth_3db=41.5480)
    elif kind == "1x2 MMI":
        expected = dict(output_1_over_input=.4, output_2_over_input=.4, total_output_over_input=.8)
    else:
        expected = dict(transmission=.4, reflection=.02)
    assert set(spec["report"]) == set(expected)
    assert {k: report[k] for k in expected} == pytest.approx(expected, abs=.001)


@pytest.mark.skipif(os.getenv("MAX_LAYOUT_LICENSED_BUILD") != "1", reason="Requires licensed Lumerical")
@pytest.mark.parametrize("exported", DEVICES, indirect=True)
def test_licensed_optical_reopen(exported):
    import lumapi
    out, _, payload = exported
    subprocess.run([sys.executable, "design.py"], cwd=out, check=True)
    project, = out.glob("design-*/fsp/inspection_design.fsp")
    cad = lumapi.FDTD(hide=True)
    try:
        cad.load(str(project))
        assert cad.getnamednumber("FDTD") == 1
        for port in payload["PORTS"]:
            assert cad.getnamednumber("FDTD::ports::" + port["name"]) == 1
        for monitor in payload["MONITORS"]:
            assert cad.getnamednumber(monitor["name"]) == 1
    finally:
        cad.close()


@pytest.mark.skipif(os.getenv("MAX_LAYOUT_LICENSED_STRAIGHT_SOLVE") != "1",
                    reason="Requires explicit opt-in for one licensed CPU solve")
@pytest.mark.parametrize("exported", ["straight"], indirect=True)
def test_licensed_straight_solve(exported):
    """Validate the passive straight at band center against an engineer-selected tolerance."""
    out, _, _ = exported
    tolerance = float(os.environ["MAX_LAYOUT_STRAIGHT_POWER_TOLERANCE"])
    assert 0 < tolerance < 1, "Supply a fractional power tolerance before starting the solve"
    subprocess.run([sys.executable, "design.py", "--run", "--cpu"], cwd=out, check=True)
    report_path, = out.glob("design-*/report.json")
    print("Licensed straight report", report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert (report_path.parent / "fsp/design.fsp").is_file()
    assert report["status"] == "solved" and report["sample_nm"] == pytest.approx(1310)
    transmission, reflection = report["transmission"], report["reflection"]
    assert math.isfinite(transmission) and math.isfinite(reflection)
    assert abs(transmission - 1) <= tolerance
    assert 0 <= reflection <= tolerance
    assert transmission + reflection <= 1 + tolerance


# Independent fixture dimensions in micrometres. The bend's FDTD region
# shifts to accommodate the transverse spans of the two port planes.
REGIONS = {
    "straight": (0, 0, 54, 7, -6.2, 2.2),
    "taper": (0, 0, 34, 9, -6.2, 2.2),
    "bend": (.45, -.45, 379.51916933, 379.51916933, -6.2, 2.2),
    "mmi": (0, 0, 65, 12, -2.125, 2.2),
    "grating": (0, 0, 58.294, 26.51, -5.2, 3.2),
}

# Name, injection axis, centre and waveguide width (None for fibre).
PORT_PLAN = {
    "straight": [("left", "x", -25, 0, 0, 1.2), ("right", "x", 25, 0, 0, 1.2)],
    "taper": [("left", "x", -15, 0, 0, 1.2), ("right", "x", 15, 0, 0, 2.5)],
    "bend": [("start", "x", -187.309585, -186.709585, 0, 1.2),
             ("end", "y", 186.709585, 187.309585, 0, 1.2)],
    "mmi": [("left_external", "x", -28.5, 0, 0, 1.2),
            ("upper_right", "x", 28.5, 1.625, 0, 1.2),
            ("lower_right", "x", 28.5, -1.625, 0, 1.2)],
    "grating": [("waveguide_point", "x", -25.147, 0, 0, 1.2),
                ("fiber_axis", "z", 2.269359, 0, 2.2, None)],
}


def check_um(obj, keys, expected):
    actual = [obj[k] * 1e6 for k in keys]
    assert actual == pytest.approx(expected, abs=1e-6), keys


def check_scene(device, payload, scene):
    import numpy as np

    region, = scene["fdtd"]
    assert region["dimension"] == "3D"
    check_um(region, ("x", "y", "x span", "y span", "z min", "z max"), REGIONS[device])
    for axis in "xyz":
        for side in ("min", "max"):
            assert region[f"{axis} {side} bc"] == "PML"
    check_um(scene["source"], ("wavelength start", "wavelength stop"), (1.26, 1.36))
    assert scene["monitor"]["frequency points"] == 101
    assert scene["monitor"]["use source limits"] is True
    assert scene["ports"]["monitor frequency points"] == 101
    plan = PORT_PLAN[device]
    source = plan[-1 if device == "grating" else 0][0]
    assert scene["ports"]["source port"] == "uid_1_" + source
    assert scene["ports"]["source mode"] == "mode 1"

    box = {"mmi": 3, "grating": 4}.get(device, 5)
    stack = [("SiO2 (Glass) - Palik", -box - .2, -.2), ("LiNbO3", -.2, 0),
             ("SiO2 (Glass) - Palik", 0, 1.2)]
    if device != "mmi":
        stack.insert(0, ("Si (Silicon) - Palik", -box - 2.2, -box - .2))
    assert len(scene["rect"]) == len(stack)
    for rect, (material, bottom, top) in zip(sorted(scene["rect"], key=lambda r: r["z min"]), stack):
        assert rect["material"] == material
        check_um(rect, ("z min", "z max"), (bottom, top))
    meshes = scene.get("mesh", [])
    assert len(meshes) == {"mmi": 4, "grating": 0}.get(device, 5)
    for mesh in meshes:
        for axis in "xyz":
            assert mesh[f"override {axis} mesh"] and 0 < mesh["d" + axis] < 2e-7

    builder, = scene["layerbuilder"]
    geometry = builder["geometry"]
    layers = list(scene["layers"].values())
    counts = {"1:0": 1, "2:0": 26} if device == "grating" else {"1:0": 7 if device == "mmi" else 1}
    assert set(geometry) == set(counts)
    assert sorted(layer["layer number"] for layer in layers) == sorted(counts)
    for layer in layers:
        assert layer["pattern material"] == "LiNbO3" and layer["process"] == "grow"
        assert layer["sidewall angle"] == 79
        check_um(layer, ("start position", "thickness"), (0, .2))
    origin = np.array([builder["x"], builder["y"]])
    assert builder["z"] == 0
    for key, count in counts.items():
        polygons = [g["vertices_um"] for g in payload["GEOMETRY"]
                    if f"{g['layer']}:{g['datatype']}" == key]
        assert len(polygons) == count
        for i, vertices in enumerate(polygons):
            world = (np.asarray(geometry[key][i]) + origin) * 1e6
            np.testing.assert_allclose(world, vertices, atol=1e-6, rtol=0)
    leads = geometry["1:0"][counts["1:0"]:]
    assert len(geometry.get("2:0", [])) == counts.get("2:0", 0)
    assert len(leads) == sum(p[-1] is not None for p in plan)
    ports = {p["name"]: p for p in scene["port"]}
    assert len(ports) == len(scene["port"]) == len(plan)
    for i, (name, axis, x, y, z, width) in enumerate(plan):
        port = ports["uid_1_" + name]
        check_um(port, "xyz", (x, y, z))
        assert port["injection axis"] == axis + "-axis"
        assert port["direction"] == ("Forward" if i == 0 else "Backward")
        if width is None:
            assert port["theta"] == 7 and port["mode selection"] == "user select"
            fiber, = scene["structuregroup"]
            assert fiber["properties"]["theta"] == 7
            continue
        mode = "fundamental TE mode" if device in ("grating", "mmi") else "fundamental mode"
        assert port["mode selection"] == mode
        # Leads extend from the physical facet through the PML, even
        # when the monitor plane sits inside the waveguide.
        along = int(axis == "y")
        transverse = 1 - along
        lead = (np.asarray(leads[i]) + origin) * 1e6
        center = (x, y)[transverse]
        assert sorted(lead[:, transverse]) == pytest.approx(
            [center - width / 2] * 2 + [center + width / 2] * 2, abs=1e-6)
        facet = payload["BOUNDING_BOX_UM"][along + (2 if i else 0)]
        facet += -1e-6 if i else 1e-6  # 1 pm overlap into the device
        edge = (region[axis] + (.5 if i else -.5) * region[axis + " span"]) * 1e6
        assert sorted(lead[:, along]) == pytest.approx(
            sorted([facet, edge + (1 if i else -1)] * 2), abs=1e-6)

    expected = {
        "mmi": [("power", "input_reference", "X", -26.5, 0),
                ("profile", "mmi_field", "Z", 0, 0)],
        "grating": [("power", "waveguide_total_power", "X", -24.147, 0),
                    ("power", "fiber_input_power", "Z", 2.257081, 2.1)],
    }.get(device, [])
    monitors = [(kind, m) for kind in ("power", "profile") for m in scene.get(kind, [])]
    assert len(monitors) == len(expected)
    for kind, name, normal, x, z in expected:
        monitor, = (m for k, m in monitors if k == kind and m["name"] == "uid_1_" + name)
        assert monitor["monitor type"] == f"2D {normal}-normal"
        check_um(monitor, "xyz", (x, 0, z))
