"""Optical benchmark reference fixtures, stop conditions and offline inspection."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1] / "prompts" / "optical-50"
FILES = {}
for directory, numbers in [(DIRECTORY, range(1, 51)), (DIRECTORY.with_name("optical-65"), range(51, 66))]:
    paths = sorted(directory.glob("*.txt"))
    if [path.name[:2] for path in paths] != [f"{i:02}" for i in numbers]:
        raise ValueError(f"Missing or duplicate prompt in {directory}")
    FILES.update({path.name[:2]: path for path in paths})

SUITES = {
    "optical-50": list(FILES)[:50],
    "optical-65": list(FILES),
    "new-15": list(FILES)[50:],
}

# Each pattern must be addressed. The example response drives scripted
# sessions only. The endpoint sees just the engineering prompt.
STOPS = {
    "43": ("Which crystal cut and propagation direction should I use?",
           (r"cut", r"propagat|direction|axis")),
    "44": ("What fiber angle and offset should I use?",
           (r"angle|tilt", r"offset|displacement")),
    "45": ("Which width is correct, 1.2 µm or 900 nm?",
           (r"width|wide", r"1\.2|1200", r"900|0\.9")),
    "46": ("Please supply calibrated resonance, group index and propagation loss.",
           (r"resonan", r"group.index|n_g", r"loss|attenuation")),
    "47": ("Etch depth exceeds the film thickness.",
           (r"etch", r"film|thickness|400", r"exceed|deeper|greater|invalid|cannot|too deep|less than")),
    "48": ("Waveguide width cannot be negative.",
           (r"width|wide", r"negativ|positive|invalid|greater than|cannot|>\s*0")),
    "49": ("Fill factor exceeds 100 percent.",
           (r"fill|duty", r"exceed|invalid|between|cannot|range|100|less than")),
    "50": ("A bend radius must be positive.",
           (r"radius|radii", r"zero|positive|invalid|greater than|cannot|>\s*0")),
}


def load_case(key):
    prompt = FILES[key].read_text().strip()
    if key in STOPS:
        return prompt, None, {}
    spec = json.loads((FILES[key].parent / "expected" / FILES[key].with_suffix(".json").name).read_text())
    quotes = {}
    for field, pattern in {
        "simulation.tfln_crystal_cut": r"[XZ]-cut",
        "simulation.propagation_direction": r"\+[XYZ]",
        "components[0].params.angle_theta": r"\d+°",
        "components[0].params.fiber_offset": r"[+−]\d+ µm|0 µm offset",
        "components[0].params.h_total": r"220 nm silicon",
        "ring_model.group_index": r"group index [\d.]+",
        "ring_model.loss_db_cm": r"[\d.]+ dB/cm",
        "ring_model.resonance_nm": r"resonance \d+ nm",
    }.items():
        matches = re.findall(pattern, prompt)
        if matches:
            quotes[field] = matches[-1]
    return prompt, spec, quotes


def scripted_stop(key):
    message = STOPS[key][0]
    if int(key) < 47:
        return [("request_clarification", {"questions": [message]})]
    return [("report_unsupported", {"reason": message})]


def correct_stop(key, reason):
    question = reason.startswith("Input needed:")
    rejection = reason.startswith("Model reported an unsupported request:")
    if not (question or (int(key) >= 47 and rejection)):
        return False
    text = reason.split(":", 1)[1]
    return all(re.search(pattern, text, re.I) for pattern in STOPS[key][1])


def inspect_build(out, reference, payload):
    """Build with a synthetic mode basis. No solve or licensed module."""
    from test_compile_spec import FAKE_LUMAPI

    stub = "RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI
    # The old synthetic basis only supplied y polarization. Supply an
    # orthogonal candidate so rotated gratings can select the x mode.
    stub += """
class Basis(FDTD):
    def getresult(self, path, name=None):
        result = super().getresult(path, name)
        if isinstance(result, dict) and 'E2' in result:
            for field in ('E2', 'H2'):
                result[field] = result[field][..., [1, 0, 2]]
        return result
FDTD = Basis
"""
    (out / "_optical_stub.py").write_text(stub)
    shutil.copy(DIRECTORY.parents[1] / "tests/recording_lumapi.py", out / "lumapi.py")
    result = subprocess.run([sys.executable, "design.py"], cwd=out, capture_output=True,
                            timeout=90, text=True)
    if result.returncode:
        raise ValueError((result.stderr or result.stdout)[-1200:])
    path, = out.glob("design-*/fsp/inspection_design.scene.json")
    if list(out.rglob("before-run.json")):
        raise ValueError("Unexpected solve request")
    scene = json.loads(path.read_text())
    check_scene(scene, reference, payload)
    return scene


def normalized_scene(scene):
    """Resolve the selected port before stripping generated instance names."""
    from copy import deepcopy
    result = deepcopy(scene)
    ports = result["port"]
    names = [port.pop("name") for port in ports]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate port names")
    source = result["ports"]["source port"]
    result["ports"]["source port"] = names.index(source) if source else None
    return result


def check_scene(scene, spec, payload):
    region, = scene["fdtd"]
    assert region["dimension"] == "3D"
    assert all(region[f"{axis} {side} bc"] == "PML" for axis in "xyz" for side in ("min", "max"))
    band = spec["wavelength"]
    for end in ("start", "stop"):
        np.testing.assert_allclose(scene["source"]["wavelength " + end] * 1e6,
                                   band[f"wavelength_{end}_um"], atol=1e-9, rtol=0)
    assert scene["monitor"]["frequency points"] == band["frequency_points"]
    assert scene["ports"]["monitor frequency points"] == band["frequency_points"]
    assert len(scene["port"]) == len(payload["PORTS"])
    ports = {p["name"]: p for p in scene["port"]}
    for expected in payload["PORTS"]:
        actual = ports[expected["name"]]
        assert actual["injection axis"] == expected["plane normal"].lower() + "-axis"
        np.testing.assert_allclose([actual[a] * 1e6 for a in "xy"], expected["center"],
                                   atol=1e-6, rtol=0)
    monitors = {m["name"]: m for k in ("power", "profile") for m in scene.get(k, [])}
    assert set(monitors) == {m["name"] for m in payload["MONITORS"]}
    for expected in payload["MONITORS"]:
        actual = monitors[expected["name"]]
        np.testing.assert_allclose([actual[a] * 1e6 for a in "xy"], expected["center"],
                                   atol=1e-6, rtol=0)
    if payload["GAUSSIAN_SOURCES"]:
        assert len(scene["gaussian"]) == 1 and not scene["ports"]["source port"]
    else:
        source, = (p for p in payload["PORTS"] if p["order"] == 1)
        assert scene["ports"]["source port"] == source["name"]
    builder, = scene["layerbuilder"]
    origin = np.array([builder["x"], builder["y"]])
    positions = {}
    for polygon in payload["GEOMETRY"]:
        layer = f"{polygon['layer']}:{polygon['datatype']}"
        index = positions.get(layer, 0)
        points = builder["geometry"][layer][index]
        np.testing.assert_allclose((np.asarray(points) + origin) * 1e6, polygon["vertices_um"],
                                   rtol=0, atol=1e-6)
        positions[layer] = index + 1
