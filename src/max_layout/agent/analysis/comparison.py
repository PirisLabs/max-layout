"""Deterministic comparison of engineering specifications and native projects."""
from collections import Counter, defaultdict
import json

from ...constants import DEFAULT_COMPONENT_VALUES
from ...simulation_settings import resolve_stack
from ..references import is_native

LABEL = {"type": "string", "pattern": "^[A-Z]+$"}
MULTI = {"references": {"type": "array", "items": LABEL, "minItems": 2,
                        "uniqueItems": True, "maxItems": 32}}
KIND = {"type": "string", "minLength": 1}
PARAMS = {"type": "array", "items": KIND, "maxItems": 30, "uniqueItems": True}
PAGE = {"start": {"type": "integer", "minimum": 1},
        "count": {"type": "integer", "minimum": 1, "maximum": 100}}
MAPPING = {"type": "array", "items": {"type": "array", "minItems": 2, "maxItems": 2,
           "items": {"type": "integer", "minimum": 1}}, "description": "User-specified pairs of one-based indexes for two references."}


def changed(a, b):
    return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])


def records(device, placements=None):
    native = is_native(device)
    for index, item in enumerate(device["components"], 1):
        kind = item["kind"]
        params = item.get("params", {})
        effective = {**DEFAULT_COMPONENT_VALUES.get(kind, {}), **params}
        pos = item if native else item.get("position", {})
        if placements:
            pos = placements[index - 1]
        placement = (pos.get("x", 0), pos.get("y", 0), pos.get("orientation_deg", item.get("orientation_deg", 0)) % 360,
                     item.get("mirrored", False))
        metadata = {k: v for k, v in item.items() if k not in {
            "kind", "params", "x", "y", "position", "orientation_deg", "mirrored", "uid", "id", "spec_id"}}
        if "geometry_field_adjacency" in effective:
            metadata["geometry_field_adjacency"] = effective.pop("geometry_field_adjacency")
        identifier = item.get("spec_id") if native else item.get("id")
        yield dict(index=index, kind=kind, uid=item.get("uid"),
                   id=identifier if isinstance(identifier, str) and identifier else None,
                   placement=placement, declared={k: v for k, v in params.items() if k in effective},
                   effective=effective, metadata=metadata)


def identity(row):
    result = {k: row[k] for k in ("index", "uid", "id", "kind") if row[k] is not None}
    for k in ("operation", "text"):
        if isinstance(row["declared"].get(k), str):
            result[k] = row["declared"][k][:120]
    return result


def group(rows, key):
    result = defaultdict(list)
    for index, row in rows.items():
        value = key(row)
        if value is not None:
            result[row["kind"], value].append(index)
    return result


def match(left, right, mapping):
    """Require several shared position anchors before using native project-local IDs."""
    a, b = left.copy(), right.copy()
    pairs = []

    def take(i, j, method):
        if i not in a or j not in b or a[i]["kind"] != b[j]["kind"]:
            raise ValueError("Mapping requires unused indexes of the same kind")
        pairs.append((a.pop(i), b.pop(j), method))

    for i, j in mapping:
        take(i, j, "user")

    def unique(key, method):
        x, y = group(a, key), group(b, key)
        for k, indexes in x.items():
            if len(indexes) == 1 and len(y.get(k, [])) == 1:
                take(indexes[0], y[k][0], method)

    unique(lambda r: r["id"], "spec_id")
    anchors = lambda r: (r["uid"], r["kind"], r["placement"])
    common = {anchors(r) for r in a.values() if r["uid"]} & {anchors(r) for r in b.values() if r["uid"]}
    if len({k[2] for k in common}) >= 3 and len(common) * 2 >= min(len(a), len(b)):
        unique(lambda r: r["uid"], "uid_with_shared_placements")
    unique(lambda r: (r["placement"], json.dumps(r["effective"], sort_keys=True)), "placement_and_params")
    unique(lambda r: r["placement"], "placement")
    unique(lambda r: json.dumps(r["effective"], sort_keys=True), "unique_parameters")
    # Never arbitrarily pair indistinguishable copies.
    shared = {r["kind"] for r in a.values()} & {r["kind"] for r in b.values()}
    return pairs, a, b, shared


def difference(left, right, mapping, start, count, parameters=None, positions=True, placements_only=False):
    pairs, a, b, shared = match(left, right, mapping)
    events = []
    totals = Counter()
    for side, remaining, action in (("before", a, "removed"), ("after", b, "added")):
        for row in remaining.values():
            status = "ambiguous" if row["kind"] in shared else action
            events.append({"status": status, side: identity(row)})
            totals[status] += 1
    for x, y, method in pairs:
        delta = {}
        if positions and x["placement"] != y["placement"]:
            delta["placement"] = [x["placement"], y["placement"]]
        if not placements_only:
            for field in ("effective", "declared", "metadata"):
                keys = changed(x[field], y[field])
                if parameters is not None:
                    keys = [k for k in keys if field != "metadata" and k in parameters]
                if keys:
                    delta[field] = keys
        if delta:
            events.append(dict(status="modified", before=identity(x), after=identity(y),
                               method=method, changes=delta))
            totals["modified"] += 1
            totals.update(delta.keys())
    return dict(matched=len(pairs), unchanged=len(pairs)-totals["modified"],
                added=totals["added"], removed=totals["removed"], ambiguous_records=totals["ambiguous"],
                modified=totals["modified"], placement_changes=totals["placement"] if positions else None,
                effective_changes=totals["effective"] if not placements_only else None,
                match_methods=dict(Counter(p[2] for p in pairs)), total_events=len(events),
                events=events[start-1:start-1+count])


class Comparison:
    def __init__(self, devices, validator):
        self.devices = devices
        self.validator = validator
        self.rows = {}

    def register(self, registry):
        add = registry.register
        common = {**MULTI, **PAGE, "kind": KIND, "mapping": MAPPING}
        add(self.diff_references, "Diff each reference against the first. Exact values. Page change events with start and count.",
            common, MULTI)
        add(self.compare_components, "Compare exact component kinds, parameter distributions and changes against the first reference.",
            {**common, "parameters": PARAMS, "compare_positions": {"type": "boolean"}}, ["references", "kind", "parameters"])
        add(self.compare_placements, "Compare saved placements as x, y in um, degrees and mirror flag.", common, MULTI)
        add(self.summarize_parameters, "Explicit and effective scalar distributions by exact kind.",
            {"id": LABEL, "kind": KIND, "parameters": PARAMS}, ["id", "kind", "parameters"])
        add(self.compare_stacks, "Compare resolved engineering material stacks.", MULTI, MULTI)
        add(self.compare_simulations, "Compare declared engineering solver and experiment settings.", MULTI, MULTI)

    def select(self, label, kind):
        if label not in self.rows:
            device = self.devices[label]
            placements = []
            if not is_native(device) and any("connect" in c for c in device["components"]):
                if self.validator.issues(device, placements=placements):
                    raise ValueError("Cannot resolve connected placement")
            self.rows[label] = {r["index"]: r for r in records(device, placements)}
        return {i: r for i, r in self.rows[label].items() if kind is None or r["kind"] == kind}

    def summarize_parameters(self, id, kind, parameters):
        rows = list(self.select(id, kind).values())
        result = {}
        entry = self.validator.entries.get(kind)
        schema = self.validator.defs.get("components__" + entry["id"], {}) if entry else {}
        props = schema.get("properties", {}).get("params", {}).get("properties", {})
        for key in parameters:
            values = [r["effective"][key] for r in rows if key in r["effective"]]
            scalar = [v for v in values if type(v) in (int, float, bool) or isinstance(v, str) and len(v) <= 250]
            counts = Counter(scalar)
            stats = dict(unit=props.get(key, {}).get("x-unit"), explicit=sum(key in r["declared"] for r in rows),
                         missing=len(rows)-len(values), omitted=len(values)-len(scalar), unique=len(counts),
                         values=[dict(value=v, count=n) for v, n in counts.most_common(25)])
            if scalar and all(type(v) in (int, float) for v in scalar):
                stats.update(minimum=min(scalar), maximum=max(scalar))
            result[key] = stats
        return dict(count=len(rows), parameters=result)

    def diff_references(self, references, kind=None, mapping=None, start=1, count=20, **options):
        if mapping and len(references) != 2:
            raise ValueError("Supply explicit mapping for one pair at a time")
        before = self.select(references[0], kind)
        return dict(baseline=references[0], comparisons={
            label: difference(before, self.select(label, kind), mapping or [], start, count, **options)
            for label in references[1:]})

    def compare_components(self, references, kind, parameters, compare_positions=True, **kwargs):
        result = self.diff_references(references, kind, parameters=parameters, positions=compare_positions, **kwargs)
        result["summaries"] = {label: self.summarize_parameters(label, kind, parameters) for label in references}
        return result

    def compare_placements(self, references, **kwargs):
        return self.diff_references(references, placements_only=True, **kwargs)

    @staticmethod
    def settings_diff(references, settings):
        base = settings[references[0]]
        return dict(baseline=references[0], settings=settings, changed_fields={
            k: changed(base, settings[k]) if base is not None and settings[k] is not None else None
            for k in references[1:]})

    def compare_stacks(self, references):
        settings = {}
        for label in references:
            stack = self.devices[label].get("stack")
            settings[label] = {str(i): layer for i, layer in enumerate(resolve_stack(stack), 1)} if stack else None
        return self.settings_diff(references, settings)

    def compare_simulations(self, references):
        keys = ("simulation", "wavelength", "report", "sweep", "optimization", "ring_model")
        settings = {k: {name: self.devices[k][name] for name in keys if name in self.devices[k]}
                    or None for k in references}
        return self.settings_diff(references, settings)
