"""Offline editor parity and driver tests, plus opt-in licensed project checks."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from max_layout import lumerical as lum
from max_layout.compiler.capabilities import OPTICAL_KINDS
from max_layout.simulation_components import optical_export_settings
from max_layout.spec_compiler import compile_spec
from max_layout.ui.lumerical_dialog import LumericalExportDialog
from max_layout.ui.window import NativeLayoutWindow, grating_lumerical_export_settings

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/tfln_grating_coupler.json"


class Editor:
    make_component = NativeLayoutWindow.make_component
    automatic_simulation_companions = NativeLayoutWindow.automatic_simulation_companions
    synchronize_automatic_simulation_companions = NativeLayoutWindow.synchronize_automatic_simulation_companions


@pytest.mark.parametrize("case", ["default", "rotated", "gaussian", "4um"])
def test_app_parity(case):
    app = QApplication.instance() or QApplication([])
    spec = json.loads(EXAMPLE.read_text())
    item = spec["components"][0]
    editor = Editor()
    editor.next_uid = 1
    editor.components = []
    parent = editor.make_component("Grating coupler", 0, 0)
    saved = grating_lumerical_export_settings({})
    saved.update(wavelength_start_um=1.26, wavelength_stop_um=1.36,
                 frequency_points=101, project_file="design.fsp", run_after_build=False)
    if case == "4um":
        parent["params"]["N"] = 25
        for row in saved["material_stack"]:
            if row["name"] == "SiO2 BOX":
                row["thickness_um"] = 4
            if row["material"] == "LiNbO3":
                row.update(thickness_um=.4, etch_depth_um=.2)
    else:
        spec["stack"] = "TFLN on SiO2"
        item["params"] = {"angle_theta": 7, "fiber_offset": 5}
    if case == "rotated":
        item["orientation_deg"] = 90
        spec["simulation"]["propagation_direction"] = "+Z"
        parent["orientation_deg"] = 90
    if case == "gaussian":
        spec["report"].remove("fiber_mode_reflection")
        item["params"].update(excitation_type="gaussian_beam", gaussian_waist_radius_um=4)
        parent["params"].update(excitation_type="gaussian_beam", gaussian_waist_radius_um=4)
    editor.components.append(parent)
    editor.components.extend(editor.automatic_simulation_companions(parent))
    editor.synchronize_automatic_simulation_companions(parent)
    scope = [("Grating", [c["uid"] for c in editor.components])]
    dialog = LumericalExportDialog(editor.components, scope, saved)
    config = dialog.configuration()
    dialog.close()
    notebook, _ = lum.generate_lumerical_notebook(editor.components, config)
    expected = lum._notebook_literal_assignments(notebook)
    driver = ast.parse(compile_spec(spec))
    actual = {n.targets[0].id: ast.literal_eval(n.value) for n in driver.body if isinstance(n, ast.Assign)}
    for key in ("SETTINGS", "MATERIAL_STACK", "PORTS", "FIBER_GEOMETRIES", "GAUSSIAN_SOURCES",
                "MONITORS", "GRATING_ANALYSIS", "BOUNDING_BOX_UM", "GEOMETRY"):
        assert actual[key] == expected[key], key


def test_rejects_ignored_inputs():
    for section, values, error in [
        ("root", {"sweep": [{"parameter": "pitch", "values": [.7, .8]}]}, "sweep"),
        ("root", {"optimization": {}}, "optimization"),
        ("simulation", {"mesh_accuracy": 4}, "mesh_accuracy"),
        ("params", {"waveguide_monitor_span_um": 1}, "waveguide_monitor_span_um"),
        ("params", {"layer": 1}, "layer"),
        ("params", {"N": 100000000}, "N"),
        ("params", {"pitch": -1}, "pitch"),
        ("params", {"gaussian_source_span_um": 5}, "Gaussian"),
    ]:
        spec = json.loads(EXAMPLE.read_text())
        target = {"root": spec, "simulation": spec["simulation"], "params": spec["components"][0]["params"]}
        target[section].update(values)
        with pytest.raises(ValueError, match=error):
            compile_spec(spec)


def test_cli_offline(tmp_path):
    path = tmp_path / "design.py"
    command = [sys.executable, str(ROOT / "scripts/compile_spec.py"), str(EXAMPLE), "-o", str(path)]
    subprocess.run(command, check=True, cwd=tmp_path)
    assert path.read_text() == compile_spec(json.loads(EXAMPLE.read_text()))
    subprocess.run([sys.executable, str(path), "--help"], cwd=tmp_path, check=True)
    assert not list(tmp_path.glob("design-*"))


def test_driver_run_is_explicit_and_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(lum, "_BUILD_CELL", """
import numpy as np
import json
def _require_decay(fdtd): pass
class Fake:
    def run(self, *args):
        Path(REMOTE_WORK, "ran").touch()
    def close(self):
        Path(REMOTE_WORK, "closed").touch()
fdtd = Fake()
""")
    monkeypatch.setattr(lum, "_REMOTE_RESOURCE_AND_SAVE", """
resource_mode = "GPU"
REMOTE_PROJECT_FILE, REMOTE_INSPECTION_PROJECT_FILE = "solved.fsp", "inspection.fsp"
Path(REMOTE_WORK, "inspection.fsp").touch()
def save_verified_project():
    Path(REMOTE_WORK, "solved.fsp").touch()
""")
    monkeypatch.setattr(lum, "_SWITCH_TO_CPU_ANALYSIS_REMOTE", "")
    monkeypatch.setattr(lum, "_GRATING_ANALYSIS_REMOTE", """
GRATING_RESULT_ARRAYS = dict(target_wavelength_m=[1.31e-6], wavelength_m=np.array([1.31e-6]),
    fiber_coupling_db=[-2], waveguide_total_transmission_db=[-1], bandwidth_1db_nm=10,
    bandwidth_3db_nm=np.nan, fiber_mode_reflection_at_target=.05)
""")
    path = tmp_path / "design.py"
    path.write_text(compile_spec(json.loads(EXAMPLE.read_text())))
    for args in ([], ["--run"]):
        before = set(tmp_path.iterdir())
        subprocess.run([sys.executable, str(path), *args], cwd=tmp_path, check=True)
        folder, = set(tmp_path.iterdir()) - before
        assert (folder / "closed").exists() and (folder / "inspection.fsp").exists()
        for name in ("ran", "solved.fsp", "report.json"):
            assert (folder / name).exists() == bool(args)
    report = json.loads((folder / "report.json").read_text())
    assert report["fiber_mode_reflection"] == .05 and report["bandwidth_3db"] is None


FAKE_LUMAPI = """
import numpy as np
from pathlib import Path
class FDTD:
    def __init__(self, **kwargs):
        self.values, self.name = {}, ""
        self.rows = RESOURCE_ROWS.copy()
    def getresource(self, solver, row=None, key=None):
        assert solver == "FDTD"
        if row is None:
            return len(self.rows)
        assert 1 <= row <= len(self.rows)
        return self.rows[row - 1][key]
    def setresource(self, solver, row, key, value):
        assert solver == "FDTD" and 1 <= row <= len(self.rows)
        if not self.gpuspecs() and self.rows[row - 1]["device type"] == "CPU":
            assert key != "active" or value
        self.rows[row - 1][key] = value
    def gpuspecs(self):
        return []
    def select(self, name):
        self.name = name
    def set(self, key, value=None):
        if key == "name":
            self.name = value
        self.values[self.name, key] = value
    def get(self, key):
        return self.values.get((self.name, key), 1.0)
    def getnamed(self, name, key, *args):
        return self.values.get((name, key), "3D" if key == "dimension" else 1.0)
    def getindex(self, material, frequency, *args):
        return np.full((np.size(frequency), 1), 1.44 if "SiO2" in str(material) else 2.2)
    def save(self, path):
        import json
        Path(path).write_text(json.dumps(self.rows))
    def run(self, solver, resource):
        Path("solved_on_" + resource).touch()
    def getresult(self, path, name=None):
        if name == "status": return 2
        if name is None:
            return "mode profiles"
        band = np.linspace(1.26e-6, 1.36e-6, 101)
        coupling = .4 * np.exp(-((band * 1e9 - 1310) / 25) ** 2)
        if "profile" in name:
            field = np.zeros((5, 5, 1, 1, 3), complex)
            field[..., 1] = 1
            data = {"lambda": np.array([1.31e-6]), "x": np.arange(5.), "y": np.arange(5.), "z": np.zeros(1)}
            for i in range(1, 60):
                data["E%d" % i] = data["H%d" % i] = field
            return data
        if name == "E":
            return dict(x=np.arange(5.) * 1e-6, y=np.arange(4.) * 1e-6,
                        f=np.array([299792458 / 1.31e-6]), E=np.ones((5, 4, 1, 1, 3)))
        if name == "T":
            return {"lambda": band, "T": np.full(101, -1.) if "input" in path else -coupling}
        if "expansion" in name:
            return {"lambda": band, "T_out": -coupling}
        return {"neff": np.full((1, 60), 1.44 if "fiber" in path else 1.82), "lambda": np.array([1.31e-6])}
    def __getattr__(self, name):
        return lambda *args, **kwargs: 1.0
"""


@pytest.mark.parametrize("devices", [("CPU",), ("GPU", "CPU"), ("CPU", "CPU")])
def test_real_driver_without_gpu(tmp_path, devices):
    """Run the actual builder and analysis. Only lumapi is replaced."""
    rows = [{"device type": device, "active": i == len(devices) - 1}
            for i, device in enumerate(devices)]
    (tmp_path / "lumapi.py").write_text(f"RESOURCE_ROWS = {rows!r}\n" + FAKE_LUMAPI)
    expected = [*rows[:-1], dict(rows[-1], processes=1, threads=min(30, os.cpu_count() or 1))]
    spec = json.loads(EXAMPLE.read_text())
    spec["components"][0]["params"]["excitation_type"] = "gaussian_beam"
    spec["report"] = ["coupling_efficiency_db", "bandwidth_1db"]
    spec["wavelength"].update(wavelength_start_um=1.25, wavelength_stop_um=1.35,
                              target_wavelength_um=1.31)
    (tmp_path / "design.py").write_text(compile_spec(spec))

    def run(*args):
        before = set(tmp_path.glob("design-*"))
        result = subprocess.run([sys.executable, "design.py", *args], cwd=tmp_path,
                                capture_output=True, text=True)
        folder, = set(tmp_path.glob("design-*")) - before
        return result, folder

    built, folder = run()
    assert built.returncode == 0, built.stderr
    assert "FSP file: " + str(folder / "fsp/inspection_design.fsp") in built.stdout
    assert not list(folder.glob("solved_on_*"))
    assert json.loads((folder / "fsp/inspection_design.fsp").read_text()) == expected
    solved, folder = run("--run", "--cpu")
    assert solved.returncode == 0, solved.stderr
    assert (folder / "solved_on_CPU").exists() and (folder / "fsp/design.fsp").exists()
    assert "CPU post-processing resource switch warning" not in solved.stdout
    assert json.loads((folder / "fsp/design.fsp").read_text()) == expected
    report = json.loads((folder / "report.json").read_text())
    assert report["sample_nm"] == pytest.approx(1310)
    assert abs(report["bandwidth_1db"] - 23.99) < .1
    failed, _ = run("--run")
    assert failed.returncode and "GPU" in failed.stderr


def test_geometry_error_is_reported():
    spec = json.loads(EXAMPLE.read_text())
    spec["components"][0]["params"]["wg_width"] = 12
    with pytest.raises(ValueError, match="taper_L must be larger"):
        compile_spec(spec)


def optical_example(kind, rotate=False):
    spec = json.loads(EXAMPLE.read_text())
    item = spec["components"][0]
    item.update(kind=kind, params={})
    spec.pop("report")
    spec["stack"] = {"GC-SOI": "SOI grating coupler (Ansys)",
                     "1x2 MMI": "TFLN MMI (3 um SiO2)",
                     "Linear Slab Etch": "Linear Slab Etch TFLN"}.get(kind, "TFLN on SiO2")
    if rotate:
        item.update(orientation_deg=90, mirrored=True)
        spec["simulation"]["propagation_direction"] = "+Z"
    if kind == "Grating coupler":
        item["params"].update(angle_theta=7, fiber_offset=5)
    if kind == "GC-SOI":
        item["params"].update(angle_theta=10, fiber_offset=2.74533)
        spec["simulation"] = dict(domain="optical", target="gc")
        spec["wavelength"].update(wavelength_start_um=1.5, wavelength_stop_um=1.6)
    if kind == "1x2 MMI":
        spec["report"] = ["output_1_over_input", "output_2_over_input", "total_output_over_input"]
    return spec


@pytest.mark.parametrize("kind", sorted(OPTICAL_KINDS))
@pytest.mark.parametrize("rotate", [False, True])
def test_automatic_export_matches_editor(kind, rotate):
    app = QApplication.instance() or QApplication([])
    spec = optical_example(kind, rotate)
    editor = Editor()
    editor.next_uid = 1
    editor.components = []
    parent = editor.make_component(kind, 0, 0)
    if rotate:
        parent.update(orientation_deg=90, mirrored=True)
    editor.components.append(parent)
    editor.components.extend(editor.automatic_simulation_companions(parent))
    saved = optical_export_settings(parent)
    saved.update(spec["wavelength"], project_file="design.fsp", run_after_build=False)
    scope = [(kind, [c["uid"] for c in editor.components])]
    dialog = LumericalExportDialog(editor.components, scope, saved)
    expected = lum.simulation_payload(editor.components, dialog.configuration())
    dialog.close()
    driver = ast.parse(compile_spec(spec))
    actual = {n.targets[0].id: ast.literal_eval(n.value) for n in driver.body if isinstance(n, ast.Assign)}
    for key in ("SETTINGS", "MATERIAL_STACK", "PORTS", "FIBER_GEOMETRIES", "GAUSSIAN_SOURCES",
                "MONITORS", "GRATING_ANALYSIS", "MMI_ANALYSIS", "BOUNDING_BOX_UM", "GEOMETRY"):
        assert actual[key] == expected[key], key


@pytest.mark.parametrize("kind", sorted(OPTICAL_KINDS))
def test_optical_build_only(tmp_path, kind):
    (tmp_path / "lumapi.py").write_text("RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI)
    (tmp_path / "design.py").write_text(compile_spec(optical_example(kind)))
    result = subprocess.run([sys.executable, "design.py"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    folder, = tmp_path.glob("design-*")
    assert (folder / "fsp/inspection_design.fsp").exists()
    assert not list(folder.glob("solved_on_*"))
    assert not (folder / "report.json").exists()


def test_mmi_cpu_report(tmp_path):
    (tmp_path / "lumapi.py").write_text("RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI)
    (tmp_path / "design.py").write_text(compile_spec(optical_example("1x2 MMI")))
    result = subprocess.run([sys.executable, "design.py", "--run", "--cpu"], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    folder, = tmp_path.glob("design-*")
    assert (folder / "mmi_analysis.npz").exists()
    report = json.loads((folder / "report.json").read_text())
    assert report["status"] == "solved"
    assert {k: report[k] for k in ("sample_nm", "output_1_over_input", "output_2_over_input", "total_output_over_input")} == pytest.approx(dict(sample_nm=1310, output_1_over_input=.4,
                                       output_2_over_input=.4, total_output_over_input=.8))


def test_optical_rejects_incompatible_stack_and_missing_receiver(monkeypatch):
    spec = optical_example("GC-SOI")
    spec["stack"] = "TFLN on SiO2"
    spec["simulation"].update(tfln_crystal_cut="X", propagation_direction="+Y")
    with pytest.raises(ValueError, match="SOI grating coupler"):
        compile_spec(spec)
    original = lum.simulation_payload

    def missing_receiver(*args):
        payload = original(*args)
        payload["PORTS"].pop()
        return payload

    monkeypatch.setattr(lum, "simulation_payload", missing_receiver)
    with pytest.raises(ValueError, match="Incomplete Straight"):
        compile_spec(optical_example("Straight"))


@pytest.mark.parametrize("kind", ["Straight", "1x2 MMI"])
@pytest.mark.skipif(os.environ.get("MAX_LAYOUT_LICENSED_BUILD") != "1",
                    reason="Explicit opt-in required for licensed port calculations")
def test_reopen_licensed_project(tmp_path, kind):
    """Build without solving, then inspect the saved project in a new CAD session."""
    import lumapi
    from max_layout.spec_compiler import compile_payload

    filename = "straight_fdtd.json" if kind == "Straight" else "mmi_fdtd.json"
    spec = json.loads((ROOT / "examples" / filename).read_text())
    payload = compile_payload(spec)
    (tmp_path / "design.py").write_text(compile_spec(spec))
    subprocess.run([sys.executable, "design.py"], cwd=tmp_path, check=True)
    project, = tmp_path.glob("design-*/fsp/inspection_design.fsp")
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


def test_soi_polygon_budget():
    spec = optical_example("GC-SOI")
    spec["components"][0]["params"].update(target_length=500, pitch=.3)
    with pytest.raises(ValueError, match="polygon budget"):
        compile_spec(spec)


def test_mmi_explicit_stack_and_settings():
    from max_layout.spec_compiler import compile_artifacts
    spec = optical_example("1x2 MMI")
    spec["stack"] = "TFLN on SiO2"
    spec["simulation"].update(simulation_time_fs=12000, pml_profile="Stabilized")
    files = compile_artifacts(spec)
    parent = json.loads(files["project.json"])["components"][0]
    saved = optical_export_settings(parent)
    assert saved["stack_preset"] == "TFLN on SiO2"
    assert saved["simulation_time_fs"] == 12000
    assert saved["pml_profile"] == "Stabilized"
    assert not saved["run_after_build"]


@pytest.mark.parametrize("kind", ["MZI + CPW modulator", "MZI + segmented-electrode modulator"])
def test_modulator_missing_masks(kind):
    from max_layout.spec_compiler import compile_payload
    spec = optical_example(kind)
    warnings = compile_payload(spec)["EXPORT_WARNINGS"]
    assert any("electrodes" in w and "[4, 9]" in w for w in warnings)
    spec["components"][0]["params"]["add_edge_coupler_tapers"] = True
    with pytest.raises(ValueError, match="not on simulated waveguide material.*7.*12.*13"):
        compile_spec(spec)


def test_reject_oblique_bend_before_build():
    spec = optical_example("Euler bend")
    spec["components"][0]["params"]["bend_angle_deg"] = 30
    with pytest.raises(ValueError, match="multiple of 90"):
        compile_spec(spec)


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("levels", [1, 3])
def test_each_cascade_leaf_has_a_receiver(routed, levels):
    from max_layout.spec_compiler import compile_payload
    spec = optical_example("Cascaded MMI", rotate=True)
    spec["components"][0]["params"].update(N_levels=levels, add_output_grating_coupler=routed)
    ports = compile_payload(spec)["PORTS"]
    assert [p["parent_port_name"] for p in ports] == ["input"] + [
        f"leaf_{i+1}" for i in range(2**levels)]
    assert ports[0]["boundary_leads"]
    assert all(bool(p.get("boundary_leads")) != routed for p in ports[1:])


def test_mmi_cost_warning_and_compact_example():
    from max_layout.spec_compiler import compile_payload
    full = compile_payload(optical_example("1x2 MMI"))
    compact = compile_payload(json.loads((ROOT / "examples/mmi_fdtd.json").read_text()))
    assert any("µm²" in w for w in full["EXPORT_WARNINGS"])
    assert not any("µm²" in w for w in compact["EXPORT_WARNINGS"])
    assert not any(p.get("boundary_leads") for p in full["PORTS"])
    assert all(p["boundary_leads"] for p in compact["PORTS"])


@pytest.mark.parametrize("kind", ["Straight", "Taper", "Euler bend", "S-bend", "Grating coupler",
                                  "1x2 MMI", "MZI + CPW modulator", "MZI + segmented-electrode modulator"])
def test_exposed_ends_cross_final_boundary(kind):
    from max_layout.spec_compiler import compile_payload
    spec = optical_example(kind, rotate=True)
    if kind == "1x2 MMI":
        spec["components"][0]["params"]["add_grating_couplers"] = False
    payload = compile_payload(spec)
    original = payload["GEOMETRY"]
    bounds = [v + d for v, d in zip(payload["BOUNDING_BOX_UM"], (-4, -3, 2, 5))]
    namespace = {}
    exec(lum._MULTIGPU_LAYER_BUILDER_HELPER_REMOTE, namespace)
    result = namespace["_with_port_leads"](original, payload["PORTS"], bounds, 1)
    extensions = result[len(original):]
    ports = [p for p in payload["PORTS"] if p.get("parent_port_name")]
    assert len(extensions) == len(ports)
    for port, strip in zip(ports, extensions):
        quadrant = round(port["outward_orientation_deg"] / 90) % 4
        axis = quadrant % 2
        sign = 1 if quadrant < 2 else -1
        extents = [point[axis] * sign for point in strip["vertices_um"]]
        assert max(extents) == pytest.approx(sign * bounds[axis + (2 if sign > 0 else 0)] + 1)
        assert min(extents) < sign * payload["BOUNDING_BOX_UM"][axis + (2 if sign > 0 else 0)]
        assert strip["layer"] in (1, 2)


def test_cascade_editor_upgrades_old_output_and_tracks_depth():
    editor = Editor()
    editor.next_uid = 1
    editor.components = []
    parent = editor.make_component("Cascaded MMI", 0, 0)
    editor.components.append(parent)
    source, old_output = editor.automatic_simulation_companions(parent)[:2]
    old_output["simulation_parent_port"] = "output"
    editor.components.extend([source, old_output])
    for levels in (3, 1, 2):
        parent["params"]["N_levels"] = levels
        editor.synchronize_automatic_simulation_companions(parent)
        assert [c["simulation_parent_port"] for c in editor.components[1:]] == [
            "input", *(f"leaf_{i+1}" for i in range(2**levels))]
        assert editor.components[1] is source
        assert len({c["uid"] for c in editor.components}) == len(editor.components)


def test_editor_rejects_moved_port_off_core():
    from max_layout.simulation_components import ComponentFactory
    factory = ComponentFactory()
    parent = factory.make_component("Straight", 0, 0)
    ports = factory.automatic_simulation_companions(parent)
    ports[0]["y"] += 1
    with pytest.raises(ValueError, match="not on simulated waveguide material"):
        lum.generate_lumerical_notebook([parent, *ports], {})


@pytest.mark.parametrize("gap_um,rotation", [(1, 0), (0, 180)])
@pytest.mark.parametrize("dragged", [False, True])
def test_manual_port_gap_or_reversed_direction_warns_only_in_editor(gap_um, rotation, dragged, monkeypatch):
    from max_layout.simulation_components import ComponentFactory
    from max_layout.compiler.optical import checked_payload
    factory = ComponentFactory()
    parent = factory.make_component("Straight", 0, 0)
    source, receiver = factory.automatic_simulation_companions(parent)
    if dragged:
        manual = receiver
        manual["auto_placed"] = False
        manual["x"] += gap_um
    else:
        manual = factory.make_component("FDTD port", receiver["x"] + gap_um, receiver["y"])
    manual["params"].update(name="facet", order=2, pos="Right")
    manual["orientation_deg"] = rotation
    scene = [parent, source, manual]
    _, warnings = lum.generate_lumerical_notebook(scene, {})
    from max_layout.ui import window
    dialogs = []
    monkeypatch.setattr(window.QMessageBox, "warning", lambda owner, title, text: dialogs.append(text))
    for manual_only in (False, True):
        window._show_optical_export_warnings(None, warnings, manual_only=manual_only)
    assert len(dialogs) == 2
    assert all("Manual port facet" in text and "outward direction" in text for text in dialogs)
    payload = lum.simulation_payload(scene, {}, allow_manual_gaps=True)
    assert len(payload["PORTS"]) == 2
    assert not next(p for p in payload["PORTS"] if p["name"] == "facet").get("boundary_leads")
    with pytest.raises(ValueError, match="facet.*not on simulated waveguide material.*direction"):
        checked_payload(scene, {}, {})


def test_editor_warns_about_oblique_port_before_running():
    from max_layout.simulation_components import ComponentFactory
    factory = ComponentFactory()
    parent = factory.make_component("Euler bend", 0, 0)
    parent["params"]["bend_angle_deg"] = 30
    ports = factory.automatic_simulation_companions(parent)
    payload = lum.simulation_payload([parent, *ports], {})
    assert any("Oblique port" in w and "30°" in w for w in payload["EXPORT_WARNINGS"])
    namespace = {"np": np}
    exec(lum._MULTIGPU_LAYER_BUILDER_HELPER_REMOTE, namespace)
    extended = namespace["_with_port_leads"]([], payload["PORTS"], payload["BOUNDING_BOX_UM"], 1)
    assert len(extended) == 2


@pytest.mark.parametrize("kind,minimum_ps", [
    ("MZI + CPW modulator", 100), ("MZI + segmented-electrode modulator", 100),
    ("Cascaded MMI", 12), ("Ring + feedline", 600)])
def test_transit_and_mesh_limits(kind, minimum_ps):
    from max_layout.spec_compiler import compile_payload, compile_artifacts
    spec = (json.loads((ROOT/"examples/ring_bus.json").read_text()) if kind == "Ring + feedline"
            else optical_example(kind))
    payload = compile_payload(spec)
    time = payload["SETTINGS"]["simulation_time_fs"]
    assert time >= minimum_ps * 1000
    assert all(0 < row["mesh_factor"] <= .1 for row in payload["MATERIAL_STACK"]
               if row["role"] == "geometry" and row["thickness_um"])
    project = json.loads(compile_artifacts(spec)["project.json"])
    assert optical_export_settings(project["components"][0])["simulation_time_fs"] == time
    spec["simulation"]["simulation_time_fs"] = 10000
    with pytest.raises(ValueError, match="simulation_time_fs"):
        compile_payload(spec)


def test_decay_and_mesh_comparison(tmp_path):
    spec = optical_example("Straight")
    spec["report"] = ["transmission", "reflection"]
    (tmp_path/"design.py").write_text(compile_spec(spec))
    fake = "RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI
    (tmp_path/"lumapi.py").write_text(fake.replace('if name == "status": return 2',
                                                  'if name == "status": return int(Path(__file__).with_name("status").read_text())'))

    def run(status, *args):
        (tmp_path/"status").write_text(str(status))
        before = set(tmp_path.glob("design-*"))
        result = subprocess.run([sys.executable, "design.py", "--run", "--cpu", *args], cwd=tmp_path,
                                text=True, capture_output=True)
        folder, = set(tmp_path.glob("design-*")) - before
        assert (folder/"report.json").exists(), result.stderr
        return result, folder/"report.json"

    stopped, path = run(1)
    assert stopped.returncode != 0
    failure = json.loads(path.read_text())
    assert failure["status"] == "not_converged" and "transmission" not in failure
    solved, path = run(2)
    assert solved.returncode == 0, solved.stderr
    args = ("--refine-mesh", "--compare", str(path), "--tolerance", ".001")
    fine, refined = run(2, *args)
    assert fine.returncode == 0, fine.stderr
    assert json.loads(refined.read_text())["mesh_convergence"] == "passed"
    changed = json.loads(path.read_text())
    changed["transmission"] += .02
    path.write_text(json.dumps(changed))
    failed, refined = run(2, *args)
    assert failed.returncode and json.loads(refined.read_text())["status"] == "not_converged"


@pytest.mark.parametrize("coupled", [.01, .1])
@pytest.mark.parametrize("side", ["upper", "lower"])
def test_reduced_ring_driver(tmp_path, side, coupled):
    from max_layout.spec_compiler import compile_payload
    spec = json.loads((ROOT/"examples/ring_model.json").read_text())
    spec["components"][0]["params"]["resonator_side"] = side
    payload = compile_payload(spec)
    assert len(payload["GEOMETRY"]) == 2
    assert payload["BOUNDING_BOX_UM"][2] < 50
    assert payload["SETTINGS"]["simulation_time_fs"] == 10000
    monitor, = payload["MONITORS"]
    x, y = monitor["center"]
    span = monitor["y span"]
    bus, arc = (np.array(g["vertices_um"]) for g in payload["GEOMETRY"])
    near = arc[abs(arc[:, 0] - x) < .1][:, 1]
    assert y - span/2 < near.min() and near.max() < y + span/2
    assert np.sign(y) == (1 if side == "upper" else -1)
    assert abs(y) - span/2 > bus[:, 1].max() + 1
    (tmp_path/"design.py").write_text(compile_spec(spec))
    fake = FAKE_LUMAPI.replace('"T_out": -coupling}', '"T_out": -np.full_like(band, .99)}').replace(
        'np.full(101, -1.) if "input" in path else -coupling', f'np.full(101, {coupled})')
    (tmp_path/"lumapi.py").write_text("RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + fake)
    result = subprocess.run([sys.executable, "design.py", "--run", "--cpu"], cwd=tmp_path,
                            capture_output=True, text=True)
    assert not result.returncode, result.stderr
    folder, = tmp_path.glob("design-*")
    report = json.loads((folder/"report.json").read_text())
    assert report["coupled_power"] == pytest.approx(coupled)
    if coupled == .1:  # 109% of the input is unphysical, so only raw powers survive.
        assert report["status"] == "partial" and report["estimated_loaded_q"] is None
        assert "account for" in report["estimate_withheld"]
        return
    assert report["status"] == "solved"
    assert report["estimated_fsr_nm"] == pytest.approx(.61, abs=.001)
    assert report["estimated_loaded_q"] > 100000
    spectrum = np.load(folder/"ring_estimate.npz")
    assert np.min(spectrum["through_power"]) < .5
