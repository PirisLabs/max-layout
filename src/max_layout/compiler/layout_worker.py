"""Private GDS worker. The parent supplies validated native components over stdin."""
import json
import math
from pathlib import Path
import sys

import gdstk

from ..gds.build import component_geometry_arrays, library_bbox_and_center, resolve_and_build
from ..gds.export import generate_python_export
from .layout import MAX_BYTES, MEMORY_BYTES


def layer_metrics(polygons):
    """Aggregate read-back polygons without sending coordinates to the model."""
    groups = {}
    for polygon in polygons:
        key = (polygon.layer, polygon.datatype)
        if len(groups) >= 4096 and key not in groups:
            raise ValueError("Too many distinct layer/datatype pairs for inspection")
        box = polygon.bounding_box()
        if box is None:
            raise ValueError("Polygon has no finite bounds")
        row = groups.setdefault(key, dict(layer=key[0], datatype=key[1], polygon_count=0,
                                         summed_area_um2=0.0, bounding_box_um=[list(p) for p in box]))
        row["polygon_count"] += 1
        row["summed_area_um2"] += polygon.area()
        bounds = row["bounding_box_um"]
        for axis in (0, 1):
            bounds[0][axis] = min(bounds[0][axis], box[0][axis])
            bounds[1][axis] = max(bounds[1][axis], box[1][axis])
    return [groups[k] for k in sorted(groups)]


def build(components, folder, inspect=False):
    footprints = {}

    def collect(component):
        polygons, _ = component_geometry_arrays(component)
        if not polygons:
            return
        boxes = [[points.min(axis=0).tolist(), points.max(axis=0).tolist()] for points, _, _ in polygons]
        bounds = [[op(b[i][axis] for b in boxes) for axis in (0, 1)] for i, op in enumerate((min, max))]
        data = {"bounds_um": bounds}
        if component["kind"] == "E-beam multipass":
            data["fields_um"] = boxes
        footprints[component["uid"]] = data

    library = resolve_and_build(components, inspect_component=collect if inspect else None)
    bounds, _ = library_bbox_and_center(library)
    grid = library.precision / library.unit
    if any(not math.isfinite(x) or abs(x / grid) >= 2**31 - 1 for pair in bounds for x in pair):
        raise ValueError("Geometry exceeds GDS coordinate range")
    path = folder / "layout.gds"
    library.write_gds(str(path))
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Layout exceeds the 64 MiB GDS export limit")
    loaded = gdstk.read_gds(str(path))
    actual, _ = library_bbox_and_center(loaded)
    if any(abs(a - b) > grid * 1.01 for pair, saved in zip(bounds, actual) for a, b in zip(pair, saved)):
        raise ValueError("GDS bounds changed during readback")
    polygons = loaded.cells[0].polygons
    layers = sorted({(p.layer, p.datatype) for p in polygons})
    if not polygons or layers != sorted({(p.layer, p.datatype) for p in library.cells[0].polygons}):
        raise ValueError("Missing geometry or layer mismatch after GDS readback")
    if not inspect:
        source = generate_python_export(components, library=library, bootstrap=False)
        compile(source, "layout.py", "exec")
        (folder / "layout.py").write_text(source, encoding="utf-8")
    summary = dict(bounding_box_um=actual, polygon_count=len(polygons), layer_datatypes=layers,
                   unit_m=loaded.unit, precision_m=loaded.precision)
    if inspect:
        summary["groups"] = layer_metrics(polygons)
        summary["footprints"] = footprints
    (folder / "geometry.json").write_text(json.dumps(summary, allow_nan=False))


def _watch_peak_memory():
    import os
    import resource
    import time

    # macOS reports ru_maxrss in bytes. This works even when ps is unavailable.
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MEMORY_BYTES:
            os.write(2, b"Layout worker exceeded 2 GiB of resident memory\n")
            os._exit(1)
        time.sleep(.1)


if __name__ == "__main__":
    if sys.platform == "darwin":
        from threading import Thread
        Thread(target=_watch_peak_memory, daemon=True).start()
    if sys.platform.startswith("linux"):
        import resource
        # Bound accidental native allocations without raising an existing limit.
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = MEMORY_BYTES
        if soft == resource.RLIM_INFINITY or soft > limit:
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    payload = json.load(sys.stdin)
    if isinstance(payload, dict):
        build(payload["inspect"], Path(sys.argv[1]), inspect=True)
    else:
        build(payload, Path(sys.argv[1]))
