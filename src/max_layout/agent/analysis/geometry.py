"""Read-only geometry measurements. Build failures never imply empty layers."""
from collections import Counter
import math

from ...compiler.importer import import_spec
from ...compiler.layout import inspect_layout
from ...constants import LAYER_NAME_MAP
from ...geometry.landmarks import cpw_bend_landmarks
from ...spec_validation import connection_budget
from ..references import is_native
from .measurements import curved_length
from .comparison import KIND, LABEL, MULTI, PAGE, identity

LAYERS = {"type": "array", "uniqueItems": True, "minItems": 1, "maxItems": 100,
          "items": {"type": "integer", "minimum": 0, "maximum": 65535}}


def path_length(row):
    try:
        return _path_length(row)
    except (ValueError, ArithmeticError, TypeError, KeyError) as error:
        return dict(status="unavailable", reason=str(error)[:200])


def _path_length(row):
    """Return geometric centerline length only for supported parameterizations."""
    kind = row["kind"]
    params = row["effective"]
    method = "declared"
    if kind in {"Straight", "CPW", "Tapered CPW", "Taper"}:
        keys = ["length"]
    elif kind in ("Euler racetrack", "S-bend", "Euler bend", "Feedline"):
        return curved_length(row)
    elif kind == "Symmetric CPW taper":
        keys = ["end_straight_length", "taper_length", "middle_straight_length"]
        method = "two end straights + two tapers + middle straight"
    elif kind == "CPW bend":
        keys = ["R_eff", "bend_angle_deg"]
        method = "signal center radius times absolute angle in radians"
    elif kind == "Racetrack":
        keys = ["radius", "coupling_length"]
        method = "two semicircles + two coupling straights"
    else:
        return dict(status="unavailable", reason="No supported centerline formula for this kind")
    if row["uid"] is not None and any(k not in row["declared"] for k in keys):
        return dict(status="unavailable", reason="Native record lacks explicit path dimensions")
    values = [params.get(k) for k in keys]
    if any(type(v) not in (float, int) or (v < 0 and k != "bend_angle_deg") for k, v in zip(keys, values)):
        return dict(status="unavailable", reason="Invalid or missing dimensions")
    if kind == "Symmetric CPW taper":
        length = 2 * (values[0] + values[1]) + values[2]
    elif kind == "CPW bend":
        cpw_bend_landmarks(params)
        length = values[0] * abs(math.radians(values[1]))
    elif kind == "Racetrack":
        length = 2 * math.pi * values[0] + 2 * values[1]
    else:
        length = values[0]
    if length <= 0 or not math.isfinite(length):
        return dict(status="unavailable", reason="Invalid path length")
    defaults = [k for k in keys if k not in row["declared"]]
    return dict(status="available", geometric_length_um=length, method=method, defaulted=defaults)


class Geometry:
    def __init__(self, comparison):
        self.comparison = comparison
        self.devices = comparison.devices
        self.cache = {}

    def register(self, registry):
        add = registry.register
        ref = {"id": LABEL}
        layer = {**ref, "layers": LAYERS}
        add(self.inspect_layers, "Check generated GDS layer occupancy, including requested empty layers.", layer, ref)
        add(self.get_bounding_box, "Generated GDS bounds and extents in um, optionally restricted to layers.", layer, ref)
        add(self.measure_geometry, "GDS polygon counts, summed areas and bounds by layer/datatype. Overlaps count twice.", layer, ref)
        add(self.compare_geometry, "Compare generated layer metrics. Equal metrics do not prove identical shapes.",
            {**MULTI, "layers": LAYERS}, MULTI)
        add(self.measure_path_length, "Geometric centerline lengths for an exact kind. No electrical or optical delay.",
            {**ref, "kind": KIND, **PAGE}, ["id", "kind"])
        add(self.measure_footprints, "Per-component polygon bounds in layout coordinates, before GDS fracturing.",
            {**ref, "kind": KIND, **PAGE}, ref)
        add(self.measure_ebeam_fields, "World-coordinate bounds of active generated write fields by component index.",
            {**ref, "index": {"type": "integer", "minimum": 1}, **PAGE}, ["id", "index"])
        add(self.inspect_connections, "List explicit attachments and connections, without inferring physical contact.",
            {**ref, **PAGE}, ref)
        add(self.inspect_polygon_groups, "List original Boolean groups with declared layer and polygon count.",
            {**ref, **PAGE}, ref)

    def build(self, label):
        device = self.devices[label]
        validator = self.comparison.validator
        if not is_native(device):
            return inspect_layout(import_spec(device, validator=validator).components)
        components = [c for c in device["components"] if validator.entries[c["kind"]]["capabilities"]["gds"]]
        if not components:
            raise ValueError("No layout components available for GDS inspection")
        # Apply the same dimension and sampling guards as the engineering importer.
        schemas, items = {}, []
        for i, c in enumerate(components):
            entry = validator.entries[c["kind"]]
            schema = validator.defs["components__" + entry["id"]]
            schemas[i, "components"] = schema
            fields = schema["properties"]["params"]["properties"]
            items.append(dict(kind=c["kind"], params={k: v for k, v in c["params"].items() if k in fields}))

        def reject(path, message, code):
            raise ValueError(f"{path}: {message}")

        connection_budget(items, range(len(items)), schemas, reject, scope="Reference")
        return inspect_layout(components)

    def metrics(self, label):
        if label not in self.cache:
            try:
                self.cache[label] = self.build(label)
            except (ValueError, KeyError, TypeError, ArithmeticError, OSError, RuntimeError, IndexError) as exc:
                self.cache[label] = {"error": str(exc)[:400]}
        result = self.cache[label]
        if "error" in result:
            raise ValueError(f"Geometry unavailable for {label}: {result['error']}")
        return result

    def inspect_layers(self, id, layers=None):
        groups = self.metrics(id)["groups"]
        names = self.devices[id].get("layer_map", LAYER_NAME_MAP)
        declared = Counter(c["params"]["layer"] for c in self.devices[id]["components"]
                           if type(c.get("params", {}).get("layer")) is int)
        named = {int(k) for k in names if str(k).isascii() and str(k).isdigit() and len(str(k)) <= 5}
        selected = layers or sorted({r["layer"] for r in groups} | named | set(declared))
        if len(selected) > 100:
            raise ValueError("Specify up to 100 layers for inspection")
        rows = []
        for layer in selected:
            parts = [r for r in groups if r["layer"] == layer]
            rows.append(dict(layer=layer, name=names.get(str(layer), names.get(layer)),
                             explicit_primary_layer_records=declared[layer],
                             polygon_count=sum(p["polygon_count"] for p in parts),
                             datatypes=[p["datatype"] for p in parts]))
        return dict(reference=id, source="generated GDS readback", layers=rows)

    def measure_geometry(self, id, layers=None):
        groups = [g for g in self.metrics(id)["groups"] if layers is None or g["layer"] in layers]
        return dict(reference=id, source="generated GDS readback", groups=groups,
                    area_method="sum of polygon areas including overlaps")

    def get_bounding_box(self, id, layers=None):
        boxes = [g["bounding_box_um"] for g in self.measure_geometry(id, layers)["groups"]]
        if not boxes:
            return dict(reference=id, status="empty", bounding_box_um=None)
        low = [min(b[0][i] for b in boxes) for i in (0, 1)]
        high = [max(b[1][i] for b in boxes) for i in (0, 1)]
        return dict(reference=id, source="generated GDS readback", bounding_box_um=[low, high],
                    width_um=high[0]-low[0], height_um=high[1]-low[1])

    def compare_geometry(self, references, layers=None):
        result = {}
        for label in references:
            try:
                result[label] = dict(occupancy=self.inspect_layers(label, layers)["layers"],
                                     bounds=self.get_bounding_box(label, layers))
            except ValueError as exc:
                result[label] = dict(status="unavailable", reason=str(exc))
        return result

    def measure_path_length(self, id, kind, start=1, count=20):
        rows = list(self.comparison.select(id, kind).values())
        return dict(total=len(rows), items=[dict(**identity(r), **path_length(r))
                                           for r in rows[start-1:start-1+count]])

    def measure_footprints(self, id, kind=None, start=1, count=20):
        footprints = self.metrics(id)["footprints"]
        rows = list(self.comparison.select(id, kind).values())
        items = []
        for row in rows[start-1:start-1+count]:
            uid = row["uid"] or row["index"]
            box = footprints.get(str(uid), {}).get("bounds_um")
            items.append(dict(**identity(row), bounds_um=box))
        return dict(total=len(rows), items=items)

    def measure_ebeam_fields(self, id, index, start=1, count=20):
        row = self.comparison.select(id, "E-beam multipass").get(index)
        if not row:
            raise ValueError("Select a one-based E-beam multipass component index")
        data = self.metrics(id)["footprints"][str(row["uid"] or index)]
        fields = data["fields_um"]
        return dict(total=len(fields), bounds_um=data["bounds_um"], fields_um=fields[start-1:start-1+count])

    def inspect_connections(self, id, start=1, count=20):
        rows = [dict(index=i, source=c.get("uid", c.get("id")), link=c.get("attachment") or c.get("connect"))
                for i, c in enumerate(self.devices[id]["components"], 1) if c.get("attachment") or c.get("connect")]
        return dict(total=len(rows), items=rows[start-1:start-1+count])

    def inspect_polygon_groups(self, id, start=1, count=20):
        rows = list(self.comparison.select(id, "Boolean geometry").values())
        return dict(total=len(rows), items=[dict(**identity(r), layer=r["effective"].get("layer"),
                    datatype=r["effective"].get("datatype"), polygons=len(r["effective"]["polygons"]))
                    for r in rows[start-1:start-1+count]])
