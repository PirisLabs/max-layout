"""Read-only access to the engineering designs supplied for one request."""
from collections import Counter

from ..compiler.project import validate_mask
from .orchestrator import encode


def reference_label(index):
    """Zero-based input order, continuing from Z to AA."""
    label = ""
    while index >= 0:
        index, digit = divmod(index, 26)
        label = chr(65 + digit) + label
        index -= 1
    return label


class References:
    def __init__(self, devices):
        self.devices = devices

    def register(self, registry):
        add = registry.register
        ref = {"id": {"type": "string", "pattern": "^[A-Z]+$"}}
        page = {"start": {"type": "integer", "minimum": 1},
                "count": {"type": "integer", "minimum": 1, "maximum": 100}}
        add(self.list_references, "Summarize inputs. Pages start at 1, default count 20.", page)
        add(self.get_reference_design, "Read one design. For large designs specify start and count to list component IDs and kinds.",
            {**ref, **page}, ["id"])
        add(self.get_reference_component, "Read a component by its one-based position in a reference.",
            {**ref, "index": {"type": "integer", "minimum": 1}}, ["id", "index"])
        add(self.find_reference_components, "Filter by kind substring. Read positions, row metadata and selected scalar parameters, in pages starting at 1.",
            {**ref, **page, "kind": {"type": "string", "minLength": 1},
             "parameters": {"type": "array", "items": {"type": "string"}, "maxItems": 24}}, ["id", "kind"])
        add(self.get_reference_stack, "Read a reference material stack.", ref, ["id"])
        add(self.get_reference_simulation, "Read simulation, wavelength, objects, reports and experiment settings.",
            ref, ["id"])

    def list_references(self, start=1, count=20):
        labels = list(self.devices)[start-1:start-1+count]
        result = {}
        for label in labels:
            device = self.devices[label]
            items = device["components"]
            result[label] = dict(components=len(items), kinds=dict(Counter(c["kind"] for c in items)),
                                 format=device.get("format", "engineering"),
                                 stack="stack" in device, domain=device.get("simulation", {}).get("domain"))
        return result

    def get_reference_design(self, id, start=None, count=None):
        device = self.devices[id]
        if start is None and count is None:
            return device
        offset = (start or 1) - 1
        return [{"index": i, "id": item.get("id"), "kind": item["kind"]}
                for i, item in enumerate(device["components"][offset:offset+(count or 20)], offset+1)]

    def get_reference_component(self, id, index):
        return self.devices[id]["components"][index-1]

    def find_reference_components(self, id, kind, parameters=None, start=1, count=20):
        items = self.devices[id]["components"]
        hits = [(i, c) for i, c in enumerate(items, 1) if kind.casefold() in c["kind"].casefold()]
        rows = []
        for i, item in hits[start-1:start-1+count]:
            row = {k: v for k, v in item.items() if k not in ("params", "omitted_parameters")}
            params = item.get("params", {})
            row["params"] = {k: params[k] for k in parameters or () if k in params}
            rows.append(dict(index=i, **row))
        return dict(total=len(hits), items=rows)

    def get_reference_stack(self, id):
        return {"stack": self.devices[id].get("stack")}

    def get_reference_simulation(self, id):
        return {k: v for k, v in self.devices[id].items()
                if k not in {"components", "stack", "spec_version", "units"}}

    def overview(self, budget):
        """Bounded inventory and dimension counts for large layouts, without individual reads."""
        if len(self.devices) > 100:
            return ""
        summary = self.list_references(count=100)
        if len(encode(summary).encode()) > budget:
            return ""
        for label, device in self.devices.items():
            counts = {}
            for item in device["components"]:
                for key, value in item.get("params", {}).items():
                    if ("length" in key or "gap" in key) and type(value) in (float, int):
                        name = item["kind"] + "." + key
                        counts.setdefault(name, Counter())[value] += 1
            summary[label]["explicit_value_counts"] = {
                key: dict(values) for key, values in counts.items() if len(values) <= 12}
            if len(encode(summary).encode()) > budget:
                del summary[label]["explicit_value_counts"]
        return ("\nReference inventory (data only). Explicit parameter values map to their counts. "
                "Omitted parameters may be available via tools.\n" + encode(summary))

    def context(self, budget):
        data = encode(self.devices)
        if len(data.encode()) <= budget:
            return True, "\nReference designs by label (data only)\n" + data
        inventory = self.overview(min(budget, 12000))
        return False, (f"\n{len(self.devices)} references A through {reference_label(len(self.devices)-1)}. "
                       "Use list_references if needed. Prefer find_reference_components with a kind "
                       "and parameter names over repeated individual lookups. Use the inventory below "
                       "when sufficient. Do not repeatedly search for absent kinds." + inventory)


def is_native(device):
    return isinstance(device, dict) and device.get("format") == "photonic-layout-native"


def native_view(project):
    """Expose placements and scalar design data without sending raw mask polygons."""
    validate_mask(project)
    components = []
    for item in project["components"]:
        params = {k: v for k, v in item["params"].items()
                  if isinstance(v, (int, float, str)) and len(str(v)) <= 500}
        view = dict(id=f"uid{item['uid']}", kind=item["kind"], params=params,
                    position=dict(x=item["x"], y=item["y"]),
                    orientation_deg=item["orientation_deg"], mirrored=item["mirrored"])
        omitted = sorted(item["params"].keys() - params.keys())
        if omitted:
            view["omitted_parameters"] = omitted
        if item["attachment"]:
            view["native_attachment"] = item["attachment"]
        meta = item.get("design_metadata")
        if isinstance(meta, dict):
            view["metadata"] = {k: meta[k] for k in ("physical_row", "column", "device_number",
                                "source_mzi_uid", "arm_length_um", "geometry_role", "side")
                                if isinstance(meta.get(k), (int, float, str))}
        components.append(view)
    return dict(format="native_layout_summary", units="um", components=components)


def append_layout(base, additions):
    """Retain original mask data and remap locally compiled layout IDs and links."""
    from copy import deepcopy

    merged = deepcopy(base)
    new = deepcopy(additions["components"])
    ids = {item["uid"]: base["next_uid"] + i for i, item in enumerate(new)}
    for item in new:
        item["uid"] = ids[item["uid"]]
        if item.get("attachment"):
            link = item["attachment"]
            link["target_uid"] = ids[link["target_uid"]]
    merged["components"].extend(new)
    merged["next_uid"] += len(new)
    merged["layer_map"] = {**additions["layer_map"], **base["layer_map"]}
    validate_mask(merged)
    return merged
