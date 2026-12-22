"""Write reviewed artifacts to a new directory using fixed file names."""
from pathlib import Path
from tempfile import TemporaryDirectory

LAYOUT_FILES = {"design.json", "project.json", "manifest.json", "layout.py", "layout.gds"}


def save_artifacts(directory, artifacts):
    directory = Path(directory)
    if set(artifacts) == {"design.json", "project.json", "design.py", "workload.json", "experiment.ipynb"}:
        pass
    elif set(artifacts) not in ({"design.json"}, {"design.json", "project.json", "design.py"}, LAYOUT_FILES):
        raise ValueError("Unexpected output names")
    with TemporaryDirectory(dir=directory.parent) as temporary:
        for name, value in artifacts.items():
            path = Path(temporary) / name
            if name == "layout.gds":
                path.write_bytes(value)
            else:
                path.write_text(value, encoding="utf-8")
        directory.mkdir()
        for name in artifacts:
            (Path(temporary) / name).rename(directory / name)
