"""Conservative field-specific matching of human design instructions.

Only original human messages are inputs. Model questions, evidence, drafts and
defaults never establish provenance. Ambiguous critical fields require input.
"""
import math
import re

from ..constants import DEFAULT_COMPONENT_VALUES
from ..simulation_settings import resolve_stack

NUMBER = r"(?<![\w.+-])(?P<n>[+-]?(?:\d+(?:\.\d+)?|\.\d+))"
UNIT = r"nm|[uµμ]m|mm|microns?|micromet(?:er|re)s?|nanomet(?:er|re)s?"
LENGTH = NUMBER + rf"\s*(?P<u>{UNIT})\b"
ANGLE = NUMBER + r"\s*(?:°|deg(?:rees?)?\b)"
JOIN = r"\s*(?:(?:is|of|at|to|=|:)\s*)?"
FIELDS = {
    "etch_depth_um": (r"etch(?:ed)?(?:[ _-]depth)?", LENGTH),
    "ln_thickness_um": (r"(?:t?ln|lithium niobate)(?: film)?(?: thickness)?", LENGTH),
    "box_thickness_um": (r"(?:box|buried oxide)(?: thickness)?", LENGTH),
    "wg_width": (r"(?:waveguide|wg)(?:[ _-]width)?", LENGTH),
    "pitch": (r"(?:grating )?(?:pitch|period)", LENGTH),
    "fiber_offset": (r"(?:fi(?:ber|bre)|beam)[ _-](?:lateral )?offset", LENGTH),
    "angle_theta": (r"(?:fi(?:ber|bre)(?:-mode)?|beam)[ _-](?:angle|tilt|excitation)|angle_theta", ANGLE),
    "N": (r"(?:number of )?(?:grating )?periods|n", NUMBER + r"(?!\w|\.\d)"),
    "fill_factor": (r"fill[ _-]factor|duty cycle", NUMBER + r"(?!\w|\.\d)(?P<percent>%)?"),
    "frequency_points": (r"(?:frequency[ _]|wavelength )?points", NUMBER + r"(?!\w|\.\d)"),
    "center_um": (r"(?:center )?wavelength|operating at|for|at", LENGTH),
}
CRITICAL = {"tfln_crystal_cut", "propagation_direction", "angle_theta", "fiber_offset"}
GRATINGS = {"Grating coupler", "GC-SOI"}


def scale(unit):
    if unit.startswith("n"):
        return .001
    return 1000 if unit == "mm" else 1


def extract(text):
    """Return values with their matching text, retaining conflicting mentions."""
    text = " ".join(text.lower().replace("−", "-").split())
    found = {}

    def add(key, value, match):
        if re.search(r"\b(?:not|avoid|except|without)\s+(?:an?\s+)?$", text[:match.start()]):
            return
        found.setdefault(key, {})[value] = match.group().strip()

    for match in re.finditer(r"\b([xyz])[ -]*cut\b|\b(?:crystal[ _])?cut\s*[:=]?\s*([xyz])\b", text):
        add("tfln_crystal_cut", (match[1] or match[2]).upper(), match)
    for match in re.finditer(r"(?<![\w+-])[+-][xyz]\b", text):
        before = text[max(0, match.start()-48):match.start()]
        after = text[match.end():match.end()+24]
        if (re.search(r"\b(?:propagat(?:e|ion|ing)|direction|along|propagation_direction)"
                      r"(?:\s+(?:direction|along|in|the|is|to))*\s*[:=]?\s*$", before)
                or re.match(r"\s*(?:axis )?propagation\b", after)
                or text.strip() == match.group()):
            add("propagation_direction", match.group().upper(), match)
    for key, (label, quantity) in FIELDS.items():
        label = rf"\b(?:{label})\b"
        patterns = [label + JOIN + quantity]
        if key != "center_um":
            patterns.append(quantity + r"[ -]+(?:wide |thick )?" + label)
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                if key == "center_um" and re.search(r"^\s*(?:-|–|to)\s*\d", text[match.end():]):
                    continue
                groups = match.groupdict()
                n = float(groups["n"]) * scale(groups.get("u", ""))
                add(key, n / 100 if groups.get("percent") else n, match)
    for m in re.finditer(rf"(\d+(?:\.\d+)?)\s*({UNIT})?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*({UNIT})\b", text):
        # A range is a band only in a wavelength context.
        if re.search(r"sample|band|wavelength|spectrum|spectral|sweep from", text[max(0, m.start()-30):m.start()]):
            add("wavelength_start_um", float(m[1]) * scale(m[2] or m[4]), m)
            add("wavelength_stop_um", float(m[3]) * scale(m[4]), m)
    return found


def values(spec):
    """Include implicit component and film defaults when comparing requirements."""
    sim = spec.get("simulation", {})
    stack = spec.get("stack")
    if stack:
        for row in resolve_stack(stack):
            if row["material"] == "LiNbO3" and row["thickness_um"] > 0:
                yield "ln_thickness_um", row["thickness_um"]
                yield "etch_depth_um", row.get("etch_depth_um", row["thickness_um"])
                for key in ("tfln_crystal_cut", "propagation_direction"):
                    yield key, sim.get(key)
            if row.get("name") == "SiO2 BOX":
                yield "box_thickness_um", row["thickness_um"]
    band = spec.get("wavelength")
    if band:
        for key in ("wavelength_start_um", "wavelength_stop_um"):
            yield key, band[key]
        yield "frequency_points", band.get("frequency_points", 31)
        yield "center_um", (band["wavelength_start_um"] + band["wavelength_stop_um"]) / 2
    for item in spec["components"]:
        kind = item["kind"]
        if kind not in GRATINGS:
            continue
        params = item.get("params", {})
        for key in ("angle_theta", "fiber_offset", "wg_width", "N", "pitch", "fill_factor"):
            if key in DEFAULT_COMPONENT_VALUES[kind]:
                yield key, params.get(key, DEFAULT_COMPONENT_VALUES[kind][key])


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def inspect(spec, prompt, answers, baseline=None):
    claims = {}
    for label, text in [("request", prompt)] + [
            (f"answer {i}", a.get("answer", a.get("requested_edit", "")))
            for i, a in enumerate(answers, 1)]:
        for key, matches in extract(text).items():
            claims[key] = (label, matches)
    rows, issues = [], []
    prior = dict(values(baseline)) if baseline else {}
    actuals = list(values(spec))
    kinds = [item["kind"] for item in spec["components"]]
    if re.search(r"\bgrating[ -]coupler\b", prompt, re.I) and not GRATINGS.intersection(kinds):
        issues.append(dict(path="components", code="contradiction",
                           message="The request names a grating coupler. Restore the component."))
    if (spec.get("simulation", {}).get("domain") == "optical" and
            re.search(r"\bTFLN\b", prompt, re.I) and "ln_thickness_um" not in dict(actuals)):
        issues.append(dict(path="stack", code="contradiction",
                           message="TFLN requires an active lithium niobate film."))
    for key, actual in actuals:
        source = "band midpoint" if key == "center_um" else "proposal/default"
        if key in claims:
            label, matches = claims[key]
            if len(matches) > 1:
                issues.append(dict(path=key, code="confirmation", message=f"Conflicting {key} values. Ask for one explicit value."))
                source = "ambiguous"
            else:
                expected, quote = next(iter(matches.items()))
                source = f"{label}: {quote}"
                if not same(expected, actual):
                    issues.append(dict(path=key, code="contradiction",
                                       message=f"{source} requires {expected}, got {actual}. Correct the draft."))
        elif key in prior and same(prior[key], actual):
            source = "input design"
        elif key in CRITICAL and (spec.get("simulation", {}).get("domain") == "optical"
                                  or any(key in c.get("params", {}) for c in spec["components"])):
            source = "unconfirmed"
            issues.append(dict(path=key, code="confirmation",
                               message=f"Ask for explicit {key} with field name and units. Proposed {actual} is unverified."))
        rows.append(dict(field=key, value=actual, source=source))
    return rows, issues
