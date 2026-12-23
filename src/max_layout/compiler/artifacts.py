"""Write reviewed artifacts to a new directory using fixed file names."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

LAYOUT_FILES = {"design.json", "project.json", "manifest.json", "layout.py", "layout.gds"}


def save_artifacts(directory, artifacts, *, verify=None):
    directory = Path(directory)
    driver = {"design.json", "project.json", "design.py"}
    experiment = driver | {"workload.json", "experiment.ipynb"}
    if set(artifacts) not in ({"design.json"}, driver, experiment, LAYOUT_FILES, LAYOUT_FILES | {"mask.project.json"}):
        raise ValueError("Unexpected output names")
    with TemporaryDirectory(dir=directory.parent) as temporary:
        for name, value in artifacts.items():
            path = Path(temporary) / name
            if name == "layout.gds":
                path.write_bytes(value)
            else:
                path.write_text(value, encoding="utf-8")
        # Check the serialized files before publishing any of them. Keep the
        # normal CLI headless. The independent editor round trip is optional.
        staged = Path(temporary)
        if "project.json" in artifacts:
            from .project import validate_project, validate_mask
            validate_project(json.loads((staged / "project.json").read_text(encoding="utf-8")))
            if "mask.project.json" in artifacts:
                mask = json.loads((staged / "mask.project.json").read_text(encoding="utf-8"))
                validate_mask(mask)
            spec = json.loads((staged / "design.json").read_text(encoding="utf-8"))
            script = "design.py" if "simulation" in spec else "layout.py"
            if script not in artifacts:
                raise ValueError(f"Missing {script} for this design")
            source = (staged / script).read_text(encoding="utf-8")
            if not source.strip() or source != artifacts[script]:
                raise ValueError(f"Incomplete write of {script}")
            try:
                compile(source, script, "exec")
            except SyntaxError as exc:
                raise ValueError(f"Invalid {script} at line {exc.lineno}: {exc.msg}") from exc
        if verify is not None:
            verify(staged)
        directory.mkdir()
        for name in artifacts:
            (Path(temporary) / name).rename(directory / name)
