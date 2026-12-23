"""Verify requested measurements at answer time, independently of model tool selection."""
from collections import Counter, defaultdict
import re

from ...constants import LAYER_NAME_MAP
from .comparison import match
from .findings import fact_values, mismatches, parse_findings
from .geometry import path_length
from .inspection import explicit, role
from .reporting import Fact, number


FAMILIES = {
    "racetrack": ("Racetrack", "Euler racetrack"),
    "cpw": ("CPW", "CPW bend", "Tapered CPW", "Symmetric CPW taper"),
    "feedline": ("Feedline",),
    "s-bend": ("S-bend",),
    "euler bend": ("Euler bend",),
    "straight": ("Straight",),
}


def counts(values):
    return ", ".join(f"{n} × {number(v)} µm" for v, n in sorted(Counter(values).items()))


def requested(prompt):
    text = prompt.casefold().replace("coplanar waveguide", "cpw").replace("feed line", "feedline")
    topics = []
    if re.search(r"\blengths?\b|\blong\b|centerline|centreline|\bspans?\b", text):
        topics.extend(name for name in FAMILIES if re.search(r"\b" + name + r"s?\b", text))
    if "cpw" not in topics and re.search(r"\bcpws?\b", text):
        topics.append("cpw")
    if re.search(r"\bdifferences?\b|\bchanges?\b|\bchanged\b|\bdiff\b", text):
        topics.append("differences")
    if re.search(r"\blabels?\b|\btitles?\b|\bmarkers?\b", text):
        topics.append("labels")
    if re.search(r"\be[ -]?beam\b|write fields?", text):
        topics.append("ebeam")
    return topics


def lengths(label, name, rows, geometry):
    available = []
    for kind in FAMILIES[name]:
        group = [r for r in rows.values() if r["kind"] == kind]
        if not group:
            continue
        available.extend(group)
        results = [path_length(row) for row in group]
        for key, metric in [("geometric_length_um", "centerline"), ("longitudinal_span_um", "axial span")]:
            values = [r[key] for r in results if key in r]
            if values:
                yield Fact(label, kind + " " + metric, counts(values), results[0].get("method", "calculated"),
                           {name + "_" + key: sorted(values)})
        errors = Counter(r["reason"] for r in results if r["status"] == "unavailable")
        for reason, n in errors.items():
            yield Fact(label, kind + " length", f"{n} unresolved · {reason}", "unavailable")
        if name == "racetrack" and len(group) > 1 and not errors:
            columns = defaultdict(list)
            for row, result in zip(group, results):
                columns[row["placement"][0]].append(result["geometric_length_um"])
            if 1 < len(columns) <= 16:
                for i, x in enumerate(sorted(columns), 1):
                    yield Fact(label, f"{kind} column {i}", counts(columns[x]), "ordered by x",
                               {f"{name}_column_{i}_um": sorted(columns[x])})
    if not available and name != "cpw":
        yield Fact(label, name + " length", "No matching standalone records", "inventory")
    if name == "cpw":
        names = geometry.devices[label].get("layer_map", LAYER_NAME_MAP)
        layers = {4, 5, 9}
        layers.update(int(k) for k, v in names.items() if str(k).isdigit() and len(str(k)) <= 5
                      and re.search(r"rf|probe|electrode|cpw", v, re.I))
        try:
            checked = geometry.inspect_layers(label, sorted(layers))["layers"]
        except ValueError as exc:
            yield Fact(label, "RF layer check", str(exc)[:250], "unavailable")
            return
        yield Fact(label, "RF layer polygon counts", ", ".join(
            f"{r['layer']} = {r['polygon_count']}" for r in checked), "GDS readback",
                   {f"layer_{r['layer']}_polygons": r["polygon_count"] for r in checked})
        if not available:
            possible = any(r["polygon_count"] or r["explicit_primary_layer_records"] for r in checked)
            possible |= any("cpw" in r["kind"].casefold() or "electrode" in r["kind"].casefold()
                            for r in rows.values())
            if possible:
                yield Fact(label, "CPW length", "No standalone CPW path. Check composite or RF geometry.", "unavailable")
            else:
                yield Fact(label, "CPW length", "Not applicable. No CPW records or geometry on checked layers.",
                           "inventory and GDS", {"cpw_present": False})


def labels(label, items):
    groups = Counter()
    for item in items:
        params = item.get("params", {})
        if item["kind"] == "Boolean geometry":
            op = str(params.get("operation", ""))
            if re.search(r"\blabel\b", op, re.I):
                groups[op[:120]] += 1
        if item["kind"] == "Text / Number":
            yield Fact(label, f"Text #{item.get('uid', item.get('id', '?'))}", str(params.get("text", ""))[:200], "declared",
                       {"title": str(params.get("text", ""))[:200]})
        if item["kind"] == "Chip outline" and "width" in params and "height" in params:
            yield Fact(label, "Chip outline", f"{params['width']} × {params['height']} µm", "declared")
    yield Fact(label, "Boolean operations marked label", str(sum(groups.values())), "component records",
               {"label_count": sum(groups.values())})
    for op, n in groups.most_common(25):
        yield Fact(label, op, str(n), "component records", {op.replace(" ", "_"): n})


def coverage(items):
    kinds = {c.get("uid"): c["kind"] for c in items}
    return {i: role(c, kinds) for i, c in enumerate(items, 1) if c["kind"] == "E-beam multipass"}


def field_diff(base, label, devices, rows):
    left, right = (devices[k]["components"] for k in (base, label))
    a, b = coverage(left), coverage(right)
    pairs, _, _, _ = match(rows[base], rows[label], [])
    totals = defaultdict(Counter)
    for x, y, _ in pairs:
        i, j = x["index"], y["index"]
        if i not in a or j not in b:
            continue
        name = a[i] if a[i] == b[j] else f"{a[i]} → {b[j]}"
        c, d = left[i-1], right[j-1]
        stats = totals[name]
        stats["matched"] += 1
        if explicit(c) and explicit(d):
            def bounds(item):
                return sorted(tuple(e["bounds"]) for e in explicit(item) if isinstance(e, dict) and "bounds" in e)
            before, after = bounds(c), bounds(d)
            if len(before) == len(explicit(c)) and len(after) == len(explicit(d)):
                stats["bounds checked"] += 1
                stats["bounds changed"] += before != after
        for key in ("manual_field_order", "manual_field_offsets"):
            stats[key + " changed"] += c["params"].get(key) != d["params"].get(key)
    for name, stats in totals.items():
        yield Fact(base + " → " + label, "E-beam " + name, ", ".join(f"{k} {v}" for k, v in stats.items()),
                   "declared fields per object", {name + "_" + k.replace(" ", "_"): v for k, v in stats.items()})


COUNT_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
               "fifteen sixteen seventeen eighteen nineteen twenty").split()
QUANTITATIVE = re.compile(
    r"(?<!\w)[-+]?\d|\buid\d+\b|\b(?:" + "|".join(COUNT_WORDS) + r")\s+(?:distinct\s+)?"
    r"(?:devices?|labels?|racetracks?|fields?|multipass|components?|objects?|polygons?|records?)\b", re.I)


def inventory_checks(records, devices):
    """Build checks once for the cited inspections, before scanning prose."""
    scopes = {r["arguments"].get("id") for r in records}
    if not scopes or not scopes.issubset(devices):
        return
    metadata = {r["arguments"]["id"] for r in records if r["tool"] == "inspect_reference_metadata"}
    if metadata == scopes:
        # Index means one-based source position, which may differ from UID.
        indices = [[i for i, c in enumerate(devices[k]["components"], 1)
                    if c["kind"] == "Text / Number"] for k in scopes]
        if all(len(row) == 1 and row == indices[0] for row in indices):
            yield re.compile(rf"\bText\s*/\s*Number component at index {indices[0][0]}\b", re.I), ""

    # Do not attribute counts across references when their scope is ambiguous.
    if len(scopes) != 1:
        return
    items = devices[next(iter(scopes))]["components"]
    if any(r["tool"] == "inspect_ebeam_coverage" for r in records):
        total = len(coverage(items))
        yield re.compile(rf"(?<![\w.+-]){total} E-beam (?:coverage|multipass) objects?\b", re.I), ""

    if not any(r["tool"] == "group_components" and r["arguments"].get("kind") == "Boolean geometry"
               and r["arguments"].get("by") == "operation" for r in records):
        return
    rows = [c for c in items if c["kind"] == "Boolean geometry"]
    if not rows:
        return
    # Layer/datatype are declared record fields, not inferred GDS occupancy.
    total = rf"(?<![\w.+-]){len(rows)} Boolean geometry records?\b"
    pairs = {(c["params"].get("layer"), c["params"].get("datatype")) for c in rows}
    if len(pairs) == 1:
        layer, datatype = pairs.pop()
        if type(layer) is int and type(datatype) is int:
            total += rf"(?:(?: in total)?,? (?:all )?on layer {layer} \(datatype {datatype}\))?"
    yield re.compile(total, re.I), ""

    groups = defaultdict(list)
    for item in rows:
        groups[item["params"].get("operation")].append(item.get("uid"))
    labels = {op for op in groups if isinstance(op, str) and re.search(r"\blabel\b", op, re.I)}
    count = str(len(labels))
    if len(labels) < len(COUNT_WORDS):
        count += "|" + COUNT_WORDS[len(labels)]
    yield re.compile(rf"(?<![\w.+-])(?:{count}) (?:distinct )?label (?:types?|operations?)\b", re.I), ""

    def check_group(match):
        ids = groups.get(match["operation"], [])
        if not ids or str(len(ids)) != match["count"]:
            return match[0]
        if match["start"]:
            if not all(type(uid) is int for uid in ids):
                return match[0]
            if (str(min(ids)) != match["start"] or str(max(ids)) != match["end"]
                    or max(ids) - min(ids) + 1 != len(set(ids))):
                return match[0]
        return ""

    yield re.compile(r'"(?P<operation>[^"\n]{1,120})"(?: operation)?(?: appears on|:| has) (?P<count>\d+) records?\b'
                     r'(?: \(uid(?P<start>\d+)[–-]uid(?P<end>\d+)\))?'), check_group


class AnswerCheck:
    def __init__(self, prompt, evidence, comparison, geometry):
        self.topics = requested(prompt)
        self.evidence = evidence
        self.comparison = comparison
        self.geometry = geometry
        self.checked = None
        self.attempts = 0
        self.verified = {}
        self.replaced_prose = False

    def collect(self):
        if self.checked is not None or not self.topics:
            return self.checked
        devices = self.comparison.devices
        base = next(iter(devices))
        rows = {k: self.comparison.select(k, None) for k in devices}
        facts = []
        for label, device in devices.items():
            items = device["components"]
            for name in self.topics:
                if name in FAMILIES:
                    facts.extend(lengths(label, name, rows[label], self.geometry))
            if "labels" in self.topics or "differences" in self.topics:
                facts.extend(labels(label, items))
            if "ebeam" in self.topics or "differences" in self.topics:
                roles = coverage(items)
                if roles or "ebeam" in self.topics:
                    facts.append(Fact(label, "E-beam multipass objects", str(len(roles)), "inventory",
                                      {"ebeam_count": len(roles)}))
                    for name, n in Counter(roles.values()).items():
                        facts.append(Fact(label, "E-beam " + name, str(n), "coverage objects",
                                          {name.replace(" ", "_") + "_count": n}))
                    if label != base:
                        facts.extend(field_diff(base, label, devices, rows))
            if "differences" in self.topics and label != base:
                diff = self.comparison.diff_references([base, label], count=1)["comparisons"][label]
                facts.append(Fact(base + " → " + label, "Component differences", ", ".join(
                    f"{key} {diff[key]}" for key in ("added", "removed", "modified", "ambiguous_records")), "comparison"))
        self.checked = self.evidence.record("answer_check", dict(references=list(devices), topics=self.topics), {}, facts)
        return self.checked

    def verify(self, ids, title, body, status, limitations, retry=True, notes=""):
        checked = self.collect()
        if checked:
            ids = [checked] + [i for i in ids if i != checked]
            facts = self.evidence.records[checked]["facts"]
            if notes.lstrip().startswith("{"):
                # Identifiers are part of the metric key. Only a value for that
                # reference, layer, column or label can support the submission.
                submitted = parse_findings(notes)
                local = fact_values(facts)
                wrong = mismatches(submitted, local)
                if not submitted or wrong:
                    self.attempts += 1
                    if retry and self.attempts == 1:
                        raise ValueError("Revise record_reference_notes before final_answer. "
                                         "Invalid JSON or unsupported findings: " + ", ".join(wrong)[:300])
                    status = "partial"
                    limitations = [*limitations, "Some submitted findings could not be verified."]
                self.verified = {k: local[k] for k in submitted if k not in wrong}
                # Never publish model numbers based on a coincidental match.
                # Local evidence supplies the quantitative part of the answer.
                if any(QUANTITATIVE.search(t) for t in [title, body, *limitations]):
                    self.replaced_prose = True
                    if QUANTITATIVE.search(title):
                        title = "Reference findings"
                    body = "\n".join(line for line in body.splitlines() if not QUANTITATIVE.search(line))
                    body = body.strip() or "See the verified findings in the measurement table."
                    if any(QUANTITATIVE.search(t) for t in limitations):
                        status = "partial"
                        limitations = [t for t in limitations if not QUANTITATIVE.search(t)]
                        limitations.append("A numerical limitation could not be verified.")
            else:
                # Legacy clients can still submit unstructured answers.
                # A number can appear in several unrelated fields. Never certify model
                # prose by looking for the same number somewhere in the report.
                cited = [self.evidence.records[i] for i in ids if i != checked]
                checks = list(inventory_checks(cited, self.comparison.devices))
                scopes = {r["arguments"].get("id") for r in cited}

                def has_numbers(text):
                    plain = re.sub(r"(?m)^\s*\d+[.)]\s+|\bE\d+\b", "", text)
                    mentioned = set(re.findall(r"\b(?:[Rr]eference|[Mm]ask|[Dd]esign) ([A-Z])\b", text))
                    mentioned.update(k for k in self.comparison.devices if re.search(rf"\b{re.escape(k)}\b(?!-)", text))
                    if mentioned <= scopes:
                        for pattern, replace in checks:
                            plain = pattern.sub(replace, plain)
                    return bool(QUANTITATIVE.search(plain))

                if any(has_numbers(t) for t in [title, body, *limitations]):
                    self.attempts += 1
                    if retry and self.attempts == 1:
                        raise ValueError("Revise final_answer. Local tables supply the numbers. Give qualitative "
                                         "interpretation only, without counts or measurements. Findings follow. "
                                         + self.evidence.table([checked])[:410])
                    title = "Reference findings" if has_numbers(title) else title
                    body = "\n".join(line for line in body.splitlines() if not has_numbers(line))
                    body = body.strip() or "See the checked measurement table."
                    limitations = [t for t in limitations if not has_numbers(t)]
                    limitations.append("Unverified numerical prose was omitted. Use the local measurements above.")
                    status = "partial"
            unknown = [f"{row.reference} · {row.metric}" for row in self.evidence.records[checked]["facts"]
                       if row.source == "unavailable"]
            if unknown:
                status = "partial"
                limitations = [*limitations, "Unavailable measurements — " + ", ".join(unknown)]
        return ids, title, body, status, limitations
