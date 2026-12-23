"""Create a portable, build-only validation kit without contacting a solver."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.spec_compiler import compile_payload, compile_spec
from optical_cases import FILES, STOPS, load_case


def package(destination):
    manifest = {}
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for key, prompt in FILES.items():
            if key in STOPS:
                continue
            _, spec, _ = load_case(key)
            payload = compile_payload(spec)
            driver = compile_spec(spec)
            compile(driver, f"{key}/design.py", "exec")
            archive.write(prompt, f"{key}/prompt.txt")
            archive.writestr(f"{key}/design.json", json.dumps(spec, indent=2) + "\n")
            archive.writestr(f"{key}/design.py", driver)
            manifest[key] = (["FDTD"] +
                             ["FDTD::ports::" + p["name"] for p in payload["PORTS"]] +
                             [m["name"] for m in payload["MONITORS"]])
        if set(manifest) != {f"{i:02}" for i in (*range(1, 43), *range(51, 66))}:
            raise ValueError("Expected 57 build cases")
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.write(ROOT / "scripts/check_optical_fsp.py", "check_optical_fsp.py")
        archive.write(ROOT / "docs/optical-validation-kit.md", "README.md")
    with destination.open("xb") as output:
        output.write(buffer.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    package(parser.parse_args().destination)
