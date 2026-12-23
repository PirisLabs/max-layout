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
    out, spec, _ = exported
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
    (out / "lumapi.py").write_text(mock)
    subprocess.run([sys.executable, "design.py"], cwd=out, check=True, timeout=90)
    build, = out.glob("design-*")
    assert (build / "fsp/inspection_design.fsp").is_file()
    assert not list(build.glob("solved_on_*")) and not (build / "report.json").exists()
    subprocess.run([sys.executable, "design.py", "--run", "--cpu"], cwd=out, check=True, timeout=90)
    solved, = set(out.glob("design-*")) - {build}
    assert (solved / "solved_on_CPU").exists()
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
