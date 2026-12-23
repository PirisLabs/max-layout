"""Run native layout construction in a bounded worker, before human approval."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

from ..runtime import source_root

TIMEOUT_SECONDS = 90
MEMORY_BYTES = 2 * 1024**3
MAX_BYTES = 64 * 1024 * 1024


def check_geometry_inputs(components):
    for i, component in enumerate(components):
        p = component["params"]
        kind = component["kind"]
        path = f"components[{i}]"
        if kind == "Boolean geometry":
            if not p["polygons"] or any(
                not isinstance(poly, list) or len(poly) < 3 or any(
                    not isinstance(pt, list) or len(pt) != 2 or
                    not all(type(v) in (float, int) and abs(v) <= 1e6 for v in pt)
                    for pt in poly) for poly in p["polygons"]
            ):
                raise ValueError(f"{path}.params.polygons requires polygons of at least three XY pairs")
        if kind == "Photonic crystal" and p["columns"] * p["rows"] > 100_000:
            raise ValueError(f"{path} exceeds the 100000-hole geometry budget")
        if kind == "GC-SOI" and p["target_length"] / p["pitch"] > 10000:
            raise ValueError(f"{path} exceeds the grating tooth budget")
        for key, value in p.items():
            if key.endswith("tolerance") and isinstance(value, (float, int)) and 0 < value < 1e-6:
                raise ValueError(f"{path}.params.{key} is below the offline tolerance limit")


def _mac_rss_bytes(pid):
    """macOS ps reports resident memory in KiB. The process can exit during sampling."""
    result = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                            timeout=2, check=False)
    return int(result.stdout) * 1024 if result.stdout.strip() else None


def _run_worker(work, components):
    # Python can import a zipapp on sys.path, but cannot chdir into the archive.
    root = source_root()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    command = [sys.executable, "-m", "max_layout.compiler.layout_worker", work]
    data = json.dumps(components, allow_nan=False).encode()
    poll_memory = sys.platform == "darwin"
    deadline = time.monotonic() + TIMEOUT_SECONDS
    with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(f"Layout exceeded {TIMEOUT_SECONDS}s. Reduce geometry complexity.")
                try:
                    timeout = min(remaining, .25) if poll_memory else remaining
                    _, stderr = proc.communicate(data, timeout=timeout)
                    return subprocess.CompletedProcess(command, proc.returncode, stderr=stderr)
                except subprocess.TimeoutExpired:
                    data = None  # communicate resumes the previous write on retry.
                    if poll_memory and proc.poll() is None:
                        try:
                            rss = _mac_rss_bytes(proc.pid)
                        except (OSError, subprocess.TimeoutExpired):
                            # Restricted macOS hosts still have the worker's own peak RSS check.
                            poll_memory = False
                            continue
                        if rss and rss > MEMORY_BYTES:
                            raise ValueError("Layout worker exceeded 2 GiB of resident memory")
        finally:
            if proc.poll() is None:
                proc.kill()


def checked_worker(work, payload):
    result = _run_worker(work, payload)
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip().splitlines()
        detail = reason[-1][:500] if reason else f"worker exit {result.returncode}"
        raise ValueError(f"Layout construction failed: {detail}")


def inspect_layout(components):
    check_geometry_inputs(components)
    with TemporaryDirectory(prefix="max-layout-inspect-") as work:
        checked_worker(work, {"inspect": components})
        return json.loads((Path(work) / "geometry.json").read_text())


def compile_layout(design):
    check_geometry_inputs(design.components)
    with TemporaryDirectory(prefix="max-layout-gds-") as work:
        folder = Path(work)
        checked_worker(work, design.components)
        gds = folder / "layout.gds"
        if gds.stat().st_size > MAX_BYTES:
            raise ValueError("Layout exceeds the 64 MiB GDS export limit")
        manifest = json.loads((folder / "geometry.json").read_text())
        manifest.update(workflow="layout", units="um", components=design.components,
                        uids=design.uids, warnings=design.warnings)
        return {"layout.gds": gds.read_bytes(), "layout.py": (folder / "layout.py").read_text(encoding="utf-8"),
                "manifest.json": json.dumps(manifest, indent=2, allow_nan=False) + "\n"}
