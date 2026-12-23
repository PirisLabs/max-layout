"""Bounded inspection of editor fields. Never expose arbitrary paths in input JSON."""
from collections import Counter, defaultdict
from itertools import islice

from .comparison import KIND, LABEL, PAGE, MULTI, match, identity

FIELDS = ("explicit_fields", "manual_field_offsets", "manual_field_order", "removed_field_keys",
          "geometry_field_adjacency", "auto_pruned_field_keys", "coverage_source_uids")
SELECT = {"type": "array", "items": {"enum": list(FIELDS)}, "uniqueItems": True, "minItems": 1}
GROUPS = ("physical_row", "column", "geometry_role", "group_id", "kind", "layer", "operation")
ROLES = {"device_ebeam_coverage": "device", "global_marker_ebeam_coverage": "global markers",
         "mask_title_ebeam_coverage": "mask title"}


def metadata(item):
    data = item.get("design_metadata")
    return data if isinstance(data, dict) else {}


def role(item, kinds):
    tagged = metadata(item).get("geometry_role")
    if isinstance(tagged, str) and tagged in ROLES:
        return ROLES[tagged]
    sources = item.get("coverage_source_uids") or []
    if sources and all(kinds.get(uid) == "Text / Number" for uid in sources):
        return "text coverage"
    return "unclassified"


def explicit(item):
    return item.get("params", {}).get("explicit_fields", [])


def field(item, name):
    if name == "coverage_source_uids":
        return item.get(name)
    return item.get("params", {}).get(name)


def coverage(items):
    kinds = {c.get("uid"): c["kind"] for c in items}
    return {i: role(c, kinds) for i, c in enumerate(items, 1) if c["kind"] == "E-beam multipass"}


def field_bounds(item):
    fields = explicit(item)
    if not isinstance(fields, list) or not fields:
        return None
    bounds = []
    for entry in fields:
        box = entry.get("bounds") if isinstance(entry, dict) else None
        if not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) for v in box):
            return None
        bounds.append(tuple(box))
    return sorted(bounds)


def coverage_stats(left, right, pairs):
    """Count matched coverage objects independently of the changes page."""
    a, b = coverage(left), coverage(right)
    totals = {}
    for x, y, _ in pairs:
        i, j = x["index"], y["index"]
        if i not in a or j not in b:
            continue
        name = a[i] if a[i] == b[j] else f"{a[i]} → {b[j]}"
        c, d = left[i-1], right[j-1]
        stats = totals.setdefault(name, dict(matched=0, bounds_checked=0, bounds_changed=0,
                                            manual_field_order_changed=0, manual_field_offsets_changed=0))
        stats["matched"] += 1
        before, after = field_bounds(c), field_bounds(d)
        if before is not None and after is not None:
            stats["bounds_checked"] += 1
            stats["bounds_changed"] += before != after
        for key in ("manual_field_order", "manual_field_offsets"):
            stats[key + "_changed"] += field(c, key) != field(d, key)
    return totals


def brief(value):
    if type(value) in (float, int, bool) or value is None:
        return value
    if isinstance(value, str):
        return value[:200]
    return {"entries": len(value)}


def page(value, start, count):
    if isinstance(value, dict):
        def compact(v):
            if isinstance(v, list) and len(v) <= 8 and all(type(x) in (int, float) for x in v):
                return v
            return brief(v)
        return dict(total=len(value), entries={k: compact(v) for k, v in
                                               islice(value.items(), start-1, start-1+count)})
    if isinstance(value, list):
        entries = []
        for v in value[start-1:start-1+count]:
            if isinstance(v, dict):
                entry = {k: brief(v[k]) for k in ("field_key", "region_name") if k in v}
                if isinstance(v.get("bounds"), list):
                    entry["bounds"] = [brief(x) for x in v["bounds"][:4]]
                entries.append(entry)
            else:
                entries.append(brief(v))
        return dict(total=len(value), entries=entries)
    return brief(value)


class Inspection:
    def __init__(self, comparison):
        self.comparison = comparison
        self.devices = comparison.devices

    def register(self, registry):
        add = registry.register
        ref = {"id": LABEL}
        add(self.inspect_reference_metadata, "Read mask titles, chip dimensions and selected packing values.", ref, ref)
        add(self.inspect_component_fields, "Page through selected nested editor fields by one-based component index.",
            {**ref, "index": {"type": "integer", "minimum": 1}, "fields": SELECT, **PAGE},
            ["id", "index", "fields"])
        add(self.compare_nested_fields, "Compare matched records. For E-beam multipass, by_role gives all device, marker and title "
            "bounds and order totals in one call. start is a one-based change offset, not a component index.",
            {**MULTI, "fields": SELECT, "kind": KIND, **PAGE}, ["references", "kind", "fields"])
        add(self.group_components, "Count component records by metadata, primary layer, operation or scalar parameter.",
            {**ref, "kind": KIND, "by": {"enum": list(GROUPS) + ["parameter"]},
             "parameter": KIND, **PAGE}, ["id", "by"])
        add(self.inspect_ebeam_coverage, "Distinguish device, title and marker coverage objects and their fields.",
            {**ref, **PAGE}, ref)

    def inspect_reference_metadata(self, id):
        data = self.devices[id]
        items = data["components"]
        packing = data.get("packing")
        packing = packing if isinstance(packing, dict) else {}
        keys = ("device_count", "physical_row_count", "devices_per_row", "row_pitch_um",
                "feedline_total_length_um", "ebeam_field_size_um", "title_uid", "title_ebeam_uid")
        return dict(description=brief(data.get("description")),
                    packing={k: brief(packing[k]) for k in keys if k in packing},
                    titles=[dict(index=i, uid=c.get("uid"), text=brief(c.get("params", {}).get("text")))
                            for i, c in enumerate(items, 1) if c["kind"] == "Text / Number"],
                    outlines=[dict(index=i, uid=c.get("uid"), width_um=c.get("params", {}).get("width"),
                                   height_um=c.get("params", {}).get("height"))
                              for i, c in enumerate(items, 1) if c["kind"] == "Chip outline"])

    def inspect_component_fields(self, id, index, fields, start=1, count=20):
        item = self.devices[id]["components"][index-1]
        return {k: page(field(item, k), start, count) for k in fields}

    def compare_nested_fields(self, references, kind, fields, start=1, count=20):
        base = references[0]
        left = self.comparison.select(base, kind)
        results = {}
        for label in references[1:]:
            pairs, a, b, _ = match(left, self.comparison.select(label, kind), [])
            changes = []
            for x, y, method in pairs:
                before = self.devices[base]["components"][x["index"]-1]
                after = self.devices[label]["components"][y["index"]-1]
                delta = [k for k in fields if field(before, k) != field(after, k)]
                if delta:
                    changes.append(dict(before=identity(x), after=identity(y), method=method, fields=delta))
            page_items = changes[start-1:start-1+count]
            result = dict(matched=len(pairs), unmatched=[len(a), len(b)], changed=len(changes),
                          changes=page_items, page=dict(start=start, returned=len(page_items),
                          next_start=start+count if start+count <= len(changes) else None))
            if start > len(changes) and changes:
                result["page"]["hint"] = "Past last change. Use start=1 for details, not the component index."
            if kind == "E-beam multipass":
                result["by_role"] = coverage_stats(self.devices[base]["components"],
                                                   self.devices[label]["components"], pairs)
            results[label] = result
        return dict(baseline=base, comparisons=results)

    def group_components(self, id, by, kind=None, parameter=None, start=1, count=20):
        if by == "parameter" and not parameter:
            raise ValueError("Specify a parameter")
        grouped = defaultdict(list)
        for i, item in enumerate(self.devices[id]["components"], 1):
            if kind and item["kind"] != kind:
                continue
            if by in ("kind", "group_id"):
                value = item.get(by)
            elif by in ("layer", "operation", "parameter"):
                value = item.get("params", {}).get(parameter if by == "parameter" else by)
            else:
                value = metadata(item).get(by)
            if isinstance(value, (dict, list)) or isinstance(value, str) and len(value) > 200:
                raise ValueError("Grouping requires a short scalar value")
            grouped[value].append(item.get("uid", i))
        return dict(total=sum(map(len, grouped.values())), group_count=len(grouped),
                    groups=[dict(value=k, count=len(v), uids_or_indices=v[:50])
                            for k, v in islice(grouped.items(), start-1, start-1+count)])

    def inspect_ebeam_coverage(self, id, start=1, count=20):
        items = self.devices[id]["components"]
        kinds = {c.get("uid"): c["kind"] for c in items}
        rows = []
        for i, item in enumerate(items, 1):
            if item["kind"] != "E-beam multipass":
                continue
            params = item.get("params", {})
            rows.append(dict(index=i, uid=item.get("uid"), role=role(item, kinds),
                             explicit_field_count=len(explicit(item)),
                             target_size_um=[params.get("target_width"), params.get("target_height")],
                             manual_order_entries=len(params.get("manual_field_order", {})),
                             manual_offset_entries=len(params.get("manual_field_offsets", {}))))
        return dict(objects=len(rows), roles=dict(Counter(r["role"] for r in rows)),
                    explicit_field_count=sum(r["explicit_field_count"] for r in rows),
                    items=rows[start-1:start-1+count])
