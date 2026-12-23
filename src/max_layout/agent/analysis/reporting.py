"""Session-local evidence from local calculations. Tables never use model-supplied values."""
from collections import Counter
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import json


@dataclass(frozen=True)
class Fact:
    reference: str
    metric: str
    value: str
    source: str
    data: dict = field(default_factory=dict, compare=False)


def cell(value):
    text = " ".join(str(value).split())
    return text.replace("|", "&#124;").replace("<", "&lt;").replace("[", "&#91;")


def number(v):
    if type(v) is int:
        return f"{v:,}"
    return f"{v:,.6f}".rstrip("0").rstrip(".") if isinstance(v, float) and abs(v) >= .000001 else str(v)


def facts_for(tool, args, data):
    label = args.get("id", "")
    kind = args.get("kind", "")
    if tool in ("compare_components", "summarize_parameters"):
        for ref, summary in data.get("summaries", {label: data}).items():
            yield Fact(ref, kind + " records", str(summary["count"]), "inventory")
            for key, param in summary["parameters"].items():
                unit = param["unit"] or ""
                unit = "µm" if unit == "um" else unit
                values = ", ".join(f"{entry['count']} × {number(entry['value'])} {unit}".strip()
                                   for entry in param["values"])
                if param["unique"] > len(param["values"]):
                    values += " (most frequent only)"
                if values:
                    yield Fact(ref, kind + "." + key, values,
                               f"effective, {param['explicit']} explicit of {summary['count']}")
    if tool in ("diff_references", "compare_components", "compare_placements", "compare_nested_fields"):
        for other, diff in data["comparisons"].items():
            scope = data["baseline"] + " → " + other
            for key in ("matched", "added", "removed", "modified", "ambiguous_records", "placement_changes", "changed"):
                if key in diff and diff[key] is not None:
                    yield Fact(scope, (kind + " " + key).strip(), str(diff[key]), "comparison")
    if tool == "measure_path_length":
        yield Fact(label, kind + " records", str(data["total"]), "inventory")
        for key in ("geometric_length_um", "longitudinal_span_um", "straight_each_um", "bend_each_um"):
            counts = Counter(r[key] for r in data["items"] if key in r)
            if counts:
                text = ", ".join(f"{n} × {number(v)} µm" for v, n in sorted(counts.items()))
                scope = "selected page" if len(data["items"]) != data["total"] else "all records"
                yield Fact(label, kind + " " + key[:-3].replace("_", " "), text, scope)
        for reason in {r["reason"] for r in data["items"] if "reason" in r}:
            yield Fact(label, kind + " path", reason, "unavailable")
    if tool in ("inspect_layers", "compare_geometry"):
        for ref, result in ({label: data} if label else data).items():
            if result.get("status") == "unavailable":
                yield Fact(ref, "Geometry", result["reason"], "unavailable")
            for row in result.get("layers", result.get("occupancy", [])):
                yield Fact(ref, f"Layer {row['layer']} polygons", str(row["polygon_count"]), "GDS readback")
    if tool == "inspect_reference_metadata":
        for title in data["titles"]:
            yield Fact(label, f"Text #{title['uid'] or title['index']}", str(title["text"]), "declared")
        for row in data["outlines"]:
            yield Fact(label, "Chip outline", f"{row['width_um']} × {row['height_um']} µm", "declared")
    if tool == "inspect_ebeam_coverage":
        yield Fact(label, "E-beam multipass objects", str(data["objects"]), "inventory")
        for role, count in data["roles"].items():
            yield Fact(label, "E-beam " + role, str(count), "coverage objects")
    if tool == "group_components":
        for group in data["groups"]:
            yield Fact(label, f"{kind} {args['by']} = {group['value']}", str(group["count"]), "records")
    if tool in ("get_bounding_box", "measure_ebeam_fields"):
        yield Fact(label, tool, str(data.get("bounding_box_um", data.get("bounds_um"))), "bounds µm")
    if tool == "measure_geometry":
        for g in data["groups"]:
            yield Fact(label, f"Layer {g['layer']}/{g['datatype']} area",
                       number(g["summed_area_um2"]) + " µm²", "sum including overlaps")


class Evidence:
    """Wrap only inspection tools. Untrusted inputs cannot create or overwrite IDs."""
    def __init__(self, registry, devices):
        self.registry = registry
        self.records = {}
        self.revisions = {k: hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False,
                          allow_nan=False).encode()).hexdigest() for k, v in devices.items()}

    def register(self, fn, description, properties=None, required=()):
        @wraps(fn)
        def observed(**kwargs):
            result = fn(**kwargs)
            eid = self.record(fn.__name__, kwargs, result)
            if fn.__name__ == "compare_geometry":
                return {label: dict(r, evidence_id=eid) for label, r in result.items()}
            return dict(result, evidence_id=eid)
        self.registry.register(observed, description, properties, required)

    def record(self, tool, arguments, result, facts=None):
        eid = f"E{len(self.records)+1}"
        refs = arguments.get("references", [arguments.get("id")])
        self.records[eid] = dict(tool=tool, arguments=arguments,
                                 revisions={k: self.revisions[k] for k in refs if k in self.revisions},
                                 facts=list(facts_for(tool, arguments, result)) if facts is None else facts)
        return eid

    def select(self, ids):
        ids = list(dict.fromkeys(ids or self.records))
        if any(k not in self.records for k in ids):
            raise ValueError("Unknown evidence ID. Cite only IDs returned by local tools.")
        return ids

    def table(self, ids):
        rows = []
        seen = set()
        for eid in ids:
            for fact in self.records[eid]["facts"]:
                if fact in seen:
                    continue
                seen.add(fact)
                rows.append("| " + " | ".join(map(cell, [eid, fact.reference, fact.metric, fact.value, fact.source])) + " |")
        if not rows:
            return ""
        return "\n".join(["| Evidence | Reference | Measurement | Value | Basis |", "|---|---|---|---|---|", *rows])

    def report(self, analysis):
        lines = ["# " + cell(analysis["title"]), "", "Status — " + analysis["status"], "",
                 analysis.get("table", ""), "", "## Model interpretation", "",
                 analysis["answer_markdown"].replace("<", "&lt;").replace("![", "!&#91;")]
        if analysis["limitations"]:
            lines += ["", "## Limitations", ""] + ["- " + cell(s) for s in analysis["limitations"]]
        lines += ["", "## Sources", ""]
        for label, revision in self.revisions.items():
            lines.append(f"- {label} · SHA-256 `{revision}`")
        for eid in analysis["evidence_ids"]:
            entry = self.records[eid]
            args = json.dumps(entry["arguments"], ensure_ascii=False, sort_keys=True).replace("`", "\\u0060")
            lines.append(f"- {eid} · `{entry['tool']}` `{args}`")
        return "\n".join(lines).strip() + "\n"
