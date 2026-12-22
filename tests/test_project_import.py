"""Open agent specifications and round-trip them through the native editor."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from max_layout import lumerical
from max_layout.compiler.dispatcher import native_project
from max_layout.spec_compiler import compile_payload
from max_layout.ui.lumerical_dialog import LumericalExportDialog
from max_layout.ui.window import NativeLayoutWindow

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/tfln_grating_coupler.json"


def open_file(editor, path):
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
            patch.object(QMessageBox, "critical") as error:
        editor.open_project()
        assert not error.called, error.call_args


def test_import_save_reopen_matches_driver(tmp_path):
    app = QApplication.instance() or QApplication([])
    editor = NativeLayoutWindow()
    spec = json.loads(EXAMPLE.read_text())
    spec["components"][0]["params"].update(N=30, pitch=.92, wg_width=1., tooth_shape="rectangular",
                                           fdtd_port_offset_from_waveguide_end_um=3)
    spec["stack"].update(ln_thickness_um=.6, box_thickness_um=4.7, etch_depth_um=.3)
    path, saved = tmp_path / "design.json", tmp_path / "native.json"
    path.write_text(json.dumps(spec))
    open_file(editor, path)
    assert editor.project_path is None
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(saved), "")):
        editor.save_project()
    assert json.loads(path.read_text()) == spec
    open_file(editor, saved)
    assert editor.project_path == saved
    scene = editor.components
    assert [c["uid"] for c in scene] == list(range(1, 7))
    assert {c["group_id"] for c in scene} == {"G1"}
    assert all(c["simulation_parent_uid"] == 1 for c in scene[1:])
    assert editor.next_uid == 7 and editor.next_group_id == 2
    assert scene[0]["requested_reports"] == spec["report"]
    assert scene[0]["params"]["fdtd_port_offset_from_waveguide_end_um"] == 3
    dialog = LumericalExportDialog(scene, [("Grating", list(range(1, 7)))],
                                   scene[0]["lumerical_export_settings"])
    actual = lumerical.simulation_payload(scene, dialog.configuration())
    dialog.close()
    expected = compile_payload(spec)
    assert not actual["SETTINGS"]["run_after_build"]
    for key in ("GEOMETRY", "SETTINGS", "PORTS", "FIBER_GEOMETRIES", "MONITORS", "MATERIAL_STACK"):
        assert actual[key] == expected[key], key
    editor.deleteLater()


def test_cli_project_conversion_does_not_overwrite(tmp_path):
    dest = tmp_path / "project.json"
    cmd = [sys.executable, str(ROOT / "scripts/compile_spec.py"), str(EXAMPLE), "--project", str(dest)]
    subprocess.run(cmd, check=True)
    project = json.loads(dest.read_text())
    assert project["format"] == "photonic-layout-native" and project["next_uid"] == 7
    assert subprocess.run(cmd).returncode != 0
    assert json.loads(dest.read_text()) == project


def test_connected_layout_retains_native_attachment():
    scene = native_project(json.loads((ROOT / "examples/connected_layout.json").read_text()))
    guide, bend = scene["components"]
    assert bend["attachment"]["target_uid"] == guide["uid"]
    assert bend["attachment"]["target_port"] == "right"
    assert scene["next_uid"] == 3


def test_invalid_spec_preserves_open_scene(tmp_path):
    app = QApplication.instance() or QApplication([])
    editor = NativeLayoutWindow()
    open_file(editor, EXAMPLE)
    before = editor.snapshot()
    path = tmp_path / "bad.json"
    path.write_text('{"spec_version":1,"components":[{"kind":"Straight","params":{"width":-3}}]}')
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
            patch.object(QMessageBox, "critical") as error:
        editor.open_project()
        assert "width" in error.call_args.args[-1]
    assert editor.snapshot() == before
    editor.deleteLater()


def test_engineering_and_native_contracts_are_independent():
    import pytest
    from max_layout.compiler.dispatcher import resolve_workflow
    from max_layout.compiler.optical import prepare_scene
    from max_layout.compiler.project import project_payload, validate_project
    from max_layout.spec_validation import SpecValidator

    spec = json.loads(EXAMPLE.read_text())
    original = json.dumps(spec)
    _, design = resolve_workflow(spec)
    components, settings, _ = prepare_scene(spec, design)
    before = json.dumps(components)
    project = project_payload(spec, design, components, settings)
    assert json.dumps(spec) == original and json.dumps(components) == before
    validate_project(project)
    assert SpecValidator().issues(project)[0]["code"] == "wrong_format"
    with pytest.raises(ValueError, match="design.json"):
        validate_project(spec)
    project["components"][0]["params"]["pitch"] = 99
    assert json.dumps(components) == before


def test_broken_native_links_fail_even_if_schema_types_are_correct():
    import pytest
    from copy import deepcopy
    from max_layout.compiler.project import validate_project

    project = native_project(json.loads(EXAMPLE.read_text()))
    for key, value, reason in [("uid", 1, "duplicate"), ("simulation_parent_uid", 99, "parent_uid")]:
        broken = deepcopy(project)
        broken["components"][1][key] = value
        with pytest.raises(ValueError, match=reason):
            validate_project(broken)
    project["next_uid"] = 2
    with pytest.raises(ValueError, match="next_uid"):
        validate_project(project)


def test_verify_saved_examples_and_reject_stale_files(tmp_path):
    import pytest
    from max_layout.compiler.artifacts import save_artifacts
    from max_layout.spec_compiler import compile_artifacts
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from verify_export import verify
    finally:
        sys.path.pop(0)

    for example in sorted((ROOT / "examples").glob("*.json")):
        directory = tmp_path / example.stem
        data = example.read_text()
        files = compile_artifacts(json.loads(data))
        files["design.json"] = data
        save_artifacts(directory, files, verify=verify)
        assert (directory / "project.json").read_text() == files["project.json"]

    directory = tmp_path / "straight_fdtd"
    source = directory / "design.py"
    original = source.read_text()
    source.write_text("raise RuntimeError('never execute the submitted driver')\n")
    with pytest.raises(ValueError, match="design.py differs"):
        verify(directory)
    source.write_text(original)
    project = json.loads((directory / "project.json").read_text())
    project["components"][0]["params"]["width"] = 3.2
    (directory / "project.json").write_text(json.dumps(project))
    with pytest.raises(ValueError, match="project.json differs"):
        verify(directory)


def test_incomplete_artifacts_are_not_published(tmp_path):
    import pytest
    from max_layout.compiler.artifacts import save_artifacts
    from max_layout.spec_compiler import compile_artifacts
    data = EXAMPLE.read_text()
    files = compile_artifacts(json.loads(data))
    files["design.json"] = data
    folder = tmp_path / "output"
    for key, value in (("design.py", "if True:"), ("design.py", ""), ("project.json", "{}")):
        with pytest.raises(ValueError):
            save_artifacts(folder, {**files, key: value})
        assert not folder.exists()
