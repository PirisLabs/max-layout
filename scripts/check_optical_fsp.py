"""On a licensed host, build and reopen one inspection FSP without solving."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def check(root, case, output):
    import lumapi

    names = json.loads((root / "manifest.json").read_text())[case]
    output.mkdir()
    driver = output / "design.py"
    driver.write_bytes((root / case / "design.py").read_bytes())
    subprocess.run([sys.executable, "design.py"], cwd=output, check=True)
    project, = output.glob("design-*/fsp/inspection_design.fsp")
    cad = lumapi.FDTD(hide=True)
    try:
        cad.load(str(project.resolve()))
        counts = {name: int(cad.getnamednumber(name)) for name in names}
        result = dict(case=case, project=str(project.resolve()), objects=counts)
        (output / "reopen.json").write_text(json.dumps(result, indent=2))
        if any(count != 1 for count in counts.values()):
            raise ValueError(f"Expected one instance of each object: {counts}")
    finally:
        cad.close()
    print("Reopened", project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Two-digit case number 01 to 42 or 51 to 65")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    check(Path(__file__).resolve().parent, args.case, args.output)
