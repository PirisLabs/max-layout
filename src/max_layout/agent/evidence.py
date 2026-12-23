"""Verify model citations against human text, without inferring intent from a mention."""
import math
import re

from ..constants import DEFAULT_COMPONENT_VALUES
from ..simulation_settings import resolve_stack

GRATINGS = {"Grating coupler", "GC-SOI"}
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
LENGTH = r"nm|[uµμ]m|mm|microns?|micromet(?:er|re)s?|nanomet(?:er|re)s?"
QUANTITY = re.compile(rf"(?<![\w.+-])({NUMBER})\s*({LENGTH}|°|deg(?:rees?)?|%)?(?!\w)", re.I)
BAND = re.compile(rf"({NUMBER})\s*({LENGTH})?\s*(?:-|–|to)\s*({NUMBER})\s*({LENGTH})\b", re.I)


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def microns(number, unit):
    return float(number) * (.001 if unit.startswith("n") else 1000 if unit == "mm" else 1)


def contains(key, value, unit, quote):
    """Check a single cited quantity with its unit, never arbitrary scaling."""
    text = quote.lower().replace("−", "-")
    if key == "tfln_crystal_cut":
        return bool(re.search(rf"\b{value.lower()}\b", text))
    if key == "propagation_direction":
        sign, axis = value.lower()
        token = (r"(?<![\w+-])\+?" if sign == "+" else r"(?<![\w+-])-") + axis
        return bool(re.search(token + r"\b", text))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value).lower() in text
    if unit == "dB/cm":
        losses = re.findall(rf"({NUMBER})\s*db\s*/\s*cm\b", text)
        return len(losses) == 1 and same(float(losses[0]), value)
    if unit == "nm":
        lengths = [microns(n, u) * 1000 for n, u in QUANTITY.findall(text) if re.fullmatch(LENGTH, u)]
        return len(lengths) == 1 and same(lengths[0], value)
    if unit == "GHz":
        frequencies = re.findall(rf"({NUMBER})\s*ghz\b", text)
        band = re.search(rf"({NUMBER})\s*(?:ghz)?\s*(?:-|–|to)\s*({NUMBER})\s*ghz\b", text)
        if band:
            return same(float(band[1 if key == "frequency_start_ghz" else 2]), value)
        return len(frequencies) == 1 and same(float(frequencies[0]), value)
    if key in ("wavelength_start_um", "wavelength_stop_um"):
        band = BAND.search(text)
        if band:
            endpoint = (band[1], band[2] or band[4]) if key == "wavelength_start_um" else (band[3], band[4])
            return same(microns(*endpoint), value)
    candidates = []
    for number, suffix in QUANTITY.findall(text):
        if unit == "um" and re.fullmatch(LENGTH, suffix):
            candidates.append(microns(number, suffix))
        elif unit == "deg" and (suffix == "°" or suffix.startswith("deg")):
            candidates.append(float(number))
        elif unit not in ("um", "deg") and not suffix:
            candidates.append(float(number))
        elif key == "fill_factor" and suffix == "%":
            candidates.append(float(number) / 100)
    return len(candidates) == 1 and same(candidates[0], value)


def citation(quote, messages):
    """Recover context from the original input, never from a model-supplied sentence."""
    if not quote or not quote.strip():
        return None
    if quote != quote.strip():
        return None
    pattern = re.compile(re.escape(quote))
    matches = []
    for label, text in messages:
        boundaries = [m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)]
        for match in pattern.finditer(text):
            start, end = match.span()
            # Reject a digit, sign or decimal clipped from a larger value.
            if start and quote[0].isalnum() and (text[start-1].isalnum() or text[start-1] in "+-−."):
                continue
            if end < len(text) and quote[-1].isalnum() and text[end].isalnum():
                continue
            left = max([0] + [b for b in boundaries if b <= start])
            right = min([len(text)] + [b for b in boundaries if b >= end])
            entry = (label, text[left:right].strip())
            if entry not in matches:
                matches.append(entry)
            if len(matches) > 4:
                return None  # Require a more specific citation.
    if matches:
        return matches[-1][0], "\n".join(sentence for _, sentence in matches)
    return None


def fields(spec):
    """Yield canonical paths, effective values and whether each is implicit."""
    sim = spec.get("simulation", {})
    if spec.get("stack"):
        for row in resolve_stack(spec["stack"]):
            if row["material"] == "LiNbO3" and row["thickness_um"] > 0:
                yield "stack.ln_thickness_um", row["thickness_um"], False
                yield "stack.etch_depth_um", row.get("etch_depth_um", row["thickness_um"]), False
            if row.get("name") == "SiO2 BOX":
                yield "stack.box_thickness_um", row["thickness_um"], False
    for key, value in sim.items():
        if key not in ("domain", "target") and not isinstance(value, (dict, list)):
            yield "simulation." + key, value, False
    for key, value in spec.get("ring_model", {}).items():
        yield "ring_model." + key, value, False
    band = spec.get("wavelength")
    if band:
        midpoint = (band["wavelength_start_um"] + band["wavelength_stop_um"]) / 2
        for key, value in dict({"target_wavelength_um": midpoint, "frequency_points": 31}, **band).items():
            yield "wavelength." + key, value, key not in band
    for index, item in enumerate(spec["components"]):
        kind = item["kind"]
        params = item.get("params", {})
        keys = list(params)
        # Show main geometry defaults in the table. Full defaults are in review details.
        keys.extend(k for k in ("width", "length", "size", "layer", "radius", "coupling_gap",
                                "signal_width", "ground_width", "gap", "mmi_width", "mmi_length",
                                "wg_width", "N", "pitch", "fill_factor", "alpha_t")
                    if k not in params and k in DEFAULT_COMPONENT_VALUES[kind])
        for key in keys:
            value = params[key] if key in params else DEFAULT_COMPONENT_VALUES[kind][key]
            if not isinstance(value, (dict, list)):
                yield f"components[{index}].params.{key}", value, key not in params


def values(spec):
    for path, value, _ in fields(spec):
        yield path.split(".")[-1], value


def requirements(spec, validator):
    """Resolve evidence policies from the same bundle used for validation."""
    sim = spec.get("simulation", {})
    domain = sim.get("domain")
    if not domain:
        return {}
    active = {r["material"] for r in resolve_stack(spec.get("stack", [])) if r["thickness_um"] > 0}
    section = "simulation__rf" if domain == "rf" else "simulation__fdtd"
    groups = [("simulation", validator.defs[section]["properties"], True)]
    if "ring_model" in spec:
        groups.append(("ring_model", validator.root.schema["properties"]["ring_model"]["properties"], True))
    for index, item in enumerate(spec["components"]):
        schema = validator.defs["components__" + validator.entries[item["kind"]]["id"]]
        target = "target" not in sim or sim["target"] == item.get("id")
        groups.append((f"components[{index}].params", schema["properties"]["params"]["properties"], target))
    required = {}
    for prefix, properties, target in groups:
        for key, definition in properties.items():
            rule = definition.get("x-evidence")
            if not rule or rule["domain"] != domain or (rule.get("target") and not target):
                continue
            if "active_material" in rule and rule["active_material"] not in active:
                continue
            required[f"{prefix}.{key}"] = definition
    return required


# A short quote can omit a qualifier or another value elsewhere in the request.
# Check the original context as well as the quoted quantity.
UNCERTAIN = re.compile(
    r"\b(?:not|never|avoid|don't|don’t|unsure|uncertain|unknown|maybe|perhaps|possibly|"
    r"either|rather than|instead of|previous(?:ly)?|formerly|old|last|used to|was|might|undecided)\b|"
    r"\bno\s+(?!rotation|layout rotation|sweep|simulation|solve)\w+|\?", re.I)
ROLE = {
    "tfln_crystal_cut": r"\b[xyz][ -]?cut\b|\bcut\s*[:=]?\s*[xyz]\b",
    "propagation_direction": r"(?<!\w)[+-][xyz]\b|\b[xyz][ -]propagat\w*|\bpropagat\w*\s+(?:along\s+)?[xyz]\b",
    "angle_theta": rf"\b(?:fiber|fibre|tilt\w*|beam|excitation|angle_theta)\b[^,;.\d]{{0,32}}{NUMBER}\s*(?:°|deg(?:rees?)?)",
    "fiber_offset": rf"\b(?:offset|shift\w*)\b[^,;.\d+-]{{0,20}}{NUMBER}\s*(?:{LENGTH})\b|{NUMBER}\s*(?:{LENGTH})\s+(?:fiber\s+)?offset\b",
    "group_index": rf"\bgroup[ -]index\b[^,;.\d]{{0,20}}{NUMBER}|\bn_?g\b[^,;.\d]{{0,8}}{NUMBER}",
    "loss_db_cm": rf"{NUMBER}\s*db\s*/\s*cm\b",
    "resonance_nm": rf"\bresonan\w*[^,;.\d]{{0,32}}{NUMBER}\s*(?:{LENGTH})\b",
    "h_total": rf"\b(?:si|silicon)\b[^,;.\d]{{0,20}}{NUMBER}\s*(?:{LENGTH})\b|{NUMBER}\s*(?:{LENGTH})\s+(?:thick\s+)?(?:si|silicon)\b",
}


def uncertainty(key, actual, unit, messages, label, sentence):
    pattern = ROLE.get(key)
    # Scope qualifiers to the relevant clause, e.g. "Maybe X-cut, propagation +Y".
    clauses = []
    for clause in re.split(r"[,;]|(?<=[.!?])\s+", sentence):
        # Only split "with" after an actual parameter, never in "do not go with X-cut".
        first, *rest = re.split(r"\s+with\s+", clause, maxsplit=1, flags=re.I)
        if rest and any(re.search(role, first, re.I) for role in ROLE.values()):
            clauses.extend([first, rest[0]])
        else:
            clauses.append(clause)
    relevant = [part for part in clauses if pattern and re.search(pattern, part, re.I)]
    if any(UNCERTAIN.search(part) for part in relevant or [sentence]):
        return "The cited context may be negative, historical or uncertain."
    if not pattern:
        return ""
    for origin, text in reversed(messages):
        mentions = re.findall(pattern, text.replace("−", "-"), re.I)
        if mentions:
            if origin != label:
                return "A later answer mentions this field. Cite that answer or clarify."
            if any(not contains(key, actual, unit, m) for m in mentions):
                return "The request or a later answer gives a different value for this field."
            if any(contains(key, actual, unit, m) for m in re.findall(pattern, sentence, re.I)):
                return ""
        if origin == label:
            # A direct answer may consist solely of the requested quantity.
            if origin != "request" and not mentions and contains(key, actual, unit, text):
                return ""
            break
    return "The cited value is not clearly associated with this field."


FREQUENCY_RANGE = re.compile(
    rf"(?<![\w.]){NUMBER}\s*(?:[kmgt]?hz)?\s*(?:[-–—]|to|through|and)\s*{NUMBER}\s*[kmgt]?hz\b",
    re.I,
)
SIMULATION_REQUEST = re.compile(
    r"\b(?:simulat(?:e|es|ing|ion|ions)|fdtd|fde|solver|results?|s[- ]?parameters?|s[12][12]|"
    r"impedance|bandwidth|reflection|transmission|coupling efficiency|effective index|"
    r"insertion loss|return loss|frequency (?:range|sweep)|report)\b|\.fsp\b", re.I)
LAYOUT_ONLY = re.compile(
    r"\b(?:(?:layout|gds)[ -]only|only (?:the )?(?:layout|gds)|"
    r"(?:no|without|skip|omit|remove) (?:the |a |any )?(?:simulation|fdtd|solver|results?)s?|"
    r"(?:do not|don't|don’t) simulate)\b", re.I)


def missing_simulation(messages):
    """A later explicit change of scope supersedes prior requests, ordinary edits do not."""
    for _, text in reversed(messages):
        if LAYOUT_ONLY.search(text):
            return None
        band = FREQUENCY_RANGE.search(text)
        if band or SIMULATION_REQUEST.search(text):
            message = "Layout only. This draft contains no simulation or requested results."
            if band:
                message += f" Missing frequency range {band.group()}."
            return dict(path="simulation", code="missing_simulation",
                        message=message + " Choose n to request a correction before saving.")
    return None


def simulation_scope(spec, label=""):
    """Normalize explicit and implicit targets to the combined design's IDs."""
    sim = spec.get("simulation")
    if not sim:
        return None
    for index, item in enumerate(spec["components"], 1):
        if "target" not in sim or sim["target"] == item.get("id"):
            target = f"{label}{index}" if label else item.get("id")
            return dict(sim, target=target), item["kind"]


def inherited_fields(spec, devices):
    """Map each retained component by source ID and kind, never by output order."""
    output = {(item.get("id"), item["kind"]): i for i, item in enumerate(spec["components"])}
    shared = {}
    selected = set()
    scope = simulation_scope(spec)
    for label, device in devices.items():
        original = simulation_scope(device, label)
        if scope and original and scope[1] == original[1] and all(
                scope[0].get(k) == original[0].get(k) for k in ("domain", "target")):
            selected.add(label)
        for path, value, implicit in fields(device):
            if implicit:
                continue
            match = re.match(r"components\[(\d+)\]", path)
            if match:
                index = int(match[1])
                item = device["components"][index]
                ident = f"{label}{index + 1}"
                dest = output.get((ident, item["kind"]))
                if dest is not None:
                    yield f"components[{dest}]" + path[match.end():], (value, "input " + ident)
            else:
                shared.setdefault(path, []).append((label, value))
    for path, entries in shared.items():
        value = entries[0][1]
        # Never borrow a simulation setting solely from an unrelated target.
        if scope and not any(label in selected for label, _ in entries):
            continue
        if all(same(value, other) for _, other in entries):
            yield path, (value, "input " + "+".join(label for label, _ in entries))


def reference_values(devices):
    """Index explicit values for review. A matching value cannot confirm critical inputs."""
    matches = {}
    for label, device in devices.items():
        for path, value, implicit in fields(device):
            if implicit:
                continue
            match = re.match(r"components\[(\d+)\]\.params\.(.+)", path)
            if match:
                i = int(match[1])
                key = (device["components"][i]["kind"], match[2], value)
                source = f"{label}{i + 1}"
            else:
                key = (None, path, value)
                source = label
            matches.setdefault(key, []).append(source)
    return matches


def baseline_fields(spec, baseline):
    """Only inherit explicit fields on the same validated object and target."""
    def identity(item):
        return item.get("id"), item["kind"]

    def scope(design):
        target = simulation_scope(design)
        if target:
            sim, kind = target
            return sim["domain"], sim["target"], kind

    same_scope = scope(spec) == scope(baseline)
    destinations = {identity(item): i for i, item in enumerate(spec["components"])
                    if item.get("id") or len(spec["components"]) == len(baseline["components"]) == 1}
    for path, value, implicit in fields(baseline):
        if implicit:
            continue
        component = re.match(r"components\[(\d+)\]", path)
        if component:
            old = baseline["components"][int(component[1])]
            index = destinations.get(identity(old))
            if index is None:
                continue
            path = f"components[{index}]" + path[component.end():]
        elif not same_scope:
            continue
        yield path, (value, "input design")


def inspect(spec, prompt, answers, baseline, quotes, validator, *, devices=None, reference_mode=False):
    messages = [("request", prompt)] + [
        (f"answer {i}", a.get("answer", a.get("requested_edit", "")))
        for i, a in enumerate(answers, 1)]
    prior = dict(baseline_fields(spec, baseline)) if baseline else {}
    if devices:
        prior = dict(inherited_fields(spec, devices))
    matches = reference_values(devices) if reference_mode else {}
    rows, issues, warnings = [], [], []
    if not spec.get("simulation"):
        warning = missing_simulation(messages)
        if warning:
            warnings.append(warning)
    required = requirements(spec, validator)
    effective = list(fields(spec))
    supplied = {path for path, _, implicit in effective if not implicit}
    for path in sorted(required.keys() - supplied):
        issues.append(dict(path=path, code="confirmation",
                           message="Supply this field from the request or ask for clarification."))

    kinds = [item["kind"] for item in spec["components"]]
    if re.search(r"\bgrating[ -]coupler\b", prompt, re.I) and not GRATINGS.intersection(kinds):
        warnings.append(dict(path="components", code="verify_value",
                             message="The request mentions a grating coupler but none appears in the design."))
    if re.search(r"\bTFLN\b", prompt, re.I) and spec.get("simulation") and not any(
            path == "stack.ln_thickness_um" for path, _, _ in effective):
        warnings.append(dict(path="stack", code="verify_value",
                             message="The request mentions TFLN but no active LN film is present."))
    for path, actual, implicit in effective:
        key = path.split(".")[-1]
        component = re.match(r"components\[(\d+)\]", path)
        unit = "um" if key.endswith("_um") else ""
        if component:
            item = spec["components"][int(component[1])]
            schema = validator.defs["components__" + validator.entries[item["kind"]]["id"]]
            unit = schema["properties"]["params"]["properties"][key].get("x-unit", "")
        match_key = (item["kind"], key, actual) if component else (None, path, actual)
        critical = path in required
        if critical:
            unit = required[path].get("x-unit", unit)
        quote = quotes.get(path, quotes.get(key, "") if len(spec["components"]) == 1 else "")
        cited = next((hit for message in reversed(messages)
                      if (hit := citation(quote, [message]))), None)
        source = "default" if implicit else "proposal"
        sentence = ""
        if implicit and key == "target_wavelength_um":
            source = "band midpoint"
        inherited = path in prior and same(prior[path][0], actual)
        conflict = False
        if inherited and critical:
            pattern = ROLE.get(key)
            if key in ("frequency_start_ghz", "frequency_stop_ghz"):
                pattern = FREQUENCY_RANGE.pattern + r"|" + NUMBER + r"\s*GHz\b"
            for origin, text in messages:
                if not pattern or not re.search(pattern, text, re.I):
                    continue
                if not baseline:
                    conflict = True
                elif key.startswith("frequency_"):
                    conflict |= any(not contains(key, actual, "GHz", m.group()) or UNCERTAIN.search(text) is not None
                                    for m in re.finditer(pattern, text, re.I))
                else:
                    conflict |= bool(uncertainty(key, actual, unit, messages, origin, text))
        if inherited and (not quote or (baseline and critical)) and not conflict:
            source = prior[path][1]
            sentence = f"From the supplied {source}: {path} = {actual}"
        elif cited and contains(key, actual, unit, quote):
            label, sentence = cited
            source = f"{label}: {quote}"
            if critical:
                reason = uncertainty(key, actual, unit, messages, label, sentence)
                if reason:
                    issues.append(dict(path=path, code="confirmation",
                                       message=reason + " Ask for an explicit clarification."))
        elif not implicit and not critical and not quote and match_key in matches:
            source = "matches " + ", ".join(matches[match_key])
        else:
            if critical and path in supplied:
                issues.append(dict(path=path, code="confirmation",
                                   message="Supply an exact human quote containing this value and units or ask for clarification."))
            elif (cited and isinstance(actual, (int, float)) and not isinstance(actual, bool)
                  and not path.startswith("wavelength.") and len(QUANTITY.findall(quote)) == 1):
                issues.append(dict(path=path, code="confirmation",
                                   message=f"Proposed {actual} {unit} disagrees with the cited text {quote!r}. "
                                           "Correct the value or citation. Ask if the intent is unclear."))
            elif quote or not implicit:
                reason = ("no quote" if not quote else "quote not found in user text" if not cited
                          else f"check value and units against {quote!r}")
                warnings.append(dict(path=path, code="verify_value", message=f"{actual} — {reason}"))
            if quote:
                source = "unverified"
        if key == "target_wavelength_um" and any(
                p.startswith("stack.") and same(actual, value) for p, value, _ in effective):
            warnings.append(dict(path=path, code="verify_value",
                                 message="Target equals a layer dimension. Verify the optical wavelength separately."))
            source = "check wavelength"
        rows.append(dict(field=key, path=path, value=actual, unit=unit, source=source,
                         sentence=sentence, critical=critical))
    return rows, issues, warnings
