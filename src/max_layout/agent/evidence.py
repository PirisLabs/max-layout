"""Verify model citations against human text, without inferring intent from a mention."""
import math
import re

from ..constants import DEFAULT_COMPONENT_VALUES
from ..simulation_settings import resolve_stack

CRITICAL = {"tfln_crystal_cut", "propagation_direction", "angle_theta", "fiber_offset"}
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
    band = spec.get("wavelength")
    if band:
        midpoint = (band["wavelength_start_um"] + band["wavelength_stop_um"]) / 2
        for key, value in dict({"target_wavelength_um": midpoint, "frequency_points": 31}, **band).items():
            yield "wavelength." + key, value, key not in band
    for index, item in enumerate(spec["components"]):
        kind = item["kind"]
        params = item.get("params", {})
        keys = list(params)
        if kind in GRATINGS:
            keys.extend(k for k in ("angle_theta", "fiber_offset", "wg_width", "N", "pitch", "fill_factor", "alpha_t")
                        if k not in params and k in DEFAULT_COMPONENT_VALUES[kind])
        for key in keys:
            value = params[key] if key in params else DEFAULT_COMPONENT_VALUES[kind][key]
            if not isinstance(value, (dict, list)):
                yield f"components[{index}].params.{key}", value, key not in params


def values(spec):
    for path, value, _ in fields(spec):
        yield path.split(".")[-1], value


def inspect(spec, prompt, answers, baseline, quotes, validator):
    messages = [("request", prompt)] + [
        (f"answer {i}", a.get("answer", a.get("requested_edit", "")))
        for i, a in enumerate(answers, 1)]
    prior = {p: v for p, v, _ in fields(baseline)} if baseline else {}
    rows, issues, warnings = [], [], []
    effective = list(fields(spec))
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
        quote = quotes.get(path, quotes.get(key, "") if len(spec["components"]) == 1 else "")
        cited = citation(quote, messages)
        critical = key in CRITICAL and (not implicit or spec.get("simulation", {}).get("domain") == "optical")
        source = "default" if implicit else "proposal"
        sentence = ""
        if implicit and key == "target_wavelength_um":
            source = "band midpoint"
        if cited and contains(key, actual, unit, quote):
            label, sentence = cited
            source = f"mention in {label}: {quote}"
        elif not quote and path in prior and same(prior[path], actual):
            source = "input design"
            sentence = f"From the supplied input design: {path} = {actual}"
        else:
            if critical:
                issues.append(dict(path=path, code="confirmation",
                                   message="Supply an exact human quote containing this value and units or ask for clarification."))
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
