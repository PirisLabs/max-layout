#!/usr/bin/env python3
"""Recompile a saved design and check the native editor and Python outputs offline."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from validate_spec import read_spec
from max_layout.compiler.project import validate_project, validate_mask
from max_layout.spec_compiler import compile_artifacts
from max_layout.spec_validation import unique_object


def check_editor(project):
    # Exercise the desktop code on a private copy. Never save to the user's file.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from max_layout.ui.window import NativeLayoutWindow

    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory() as work:
        path = Path(work) / "project.json"
        path.write_text(json.dumps(project, allow_nan=False), encoding="utf-8")
        for stage in ("opening", "reopening"):
            editor = NativeLayoutWindow()
            try:
                editor.load_project_file(path)
                scene = json.loads(editor.snapshot())
                for key, value in scene.items():
                    if value != project[key]:
                        raise ValueError(f"Max Layout changed {key} when {stage} project.json")
                if stage == "opening":
                    editor.save_project()
            finally:
                editor.deleteLater()


def verify(directory):
    spec = read_spec(directory / "design.json")
    expected = compile_artifacts(spec)
    project = json.loads((directory / "project.json").read_bytes(), object_pairs_hook=unique_object)
    validate_project(project)
    if project != json.loads(expected["project.json"]):
        raise ValueError("project.json differs from a fresh export of design.json")
    name = "design.py" if "design.py" in expected else "layout.py"
    # A truncated driver can still be legal Python. Compare the entire file.
    # Never import or execute code supplied in the export directory.
    source = (directory / name).read_text(encoding="utf-8")
    if source != expected[name]:
        raise ValueError(f"{name} differs from a fresh export of design.json")
    compile(source, name, "exec")
    check_editor(project)
    mask_path = directory / "mask.project.json"
    if mask_path.is_file():
        mask = json.loads(mask_path.read_bytes(), object_pairs_hook=unique_object)
        validate_mask(mask)
        check_editor(mask)
    return dict(project="project.json", components=len(project["components"]), python=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing compiler or prompt output directory")
    args = parser.parse_args()
    try:
        result = verify(args.directory)
    except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError, SyntaxError) as exc:
        print("Verification failed:", exc, file=sys.stderr)
        return 1
    print(f"Max Layout opened, saved and reopened project.json ({result['components']} objects).")
    print(f"{result['python']} passed syntax checks. Both files match a fresh offline compile.")
    print("No generated Python or solver was run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
