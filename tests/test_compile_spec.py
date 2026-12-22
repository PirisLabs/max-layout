"""Compare independent GUI inputs and generated driver data without a solver."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PySide6.QtWidgets import QApplication

from max_layout import lumerical as lum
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
class Fake:
    def run(self, *args):
        Path(REMOTE_WORK, "ran").touch()
    def close(self):
        Path(REMOTE_WORK, "closed").touch()
fdtd = Fake()
""")
    monkeypatch.setattr(lum, "_REMOTE_RESOURCE_AND_SAVE", """
resource_mode = "GPU"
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
