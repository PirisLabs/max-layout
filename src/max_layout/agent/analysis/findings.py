"""Typed comparisons between submitted findings and local evidence."""
import json

from ...spec_validation import unique_object


def parse_findings(text):
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, TypeError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def fact_values(facts):
    """Never resolve a conflicting metric by whichever fact arrived last."""
    values, ambiguous = {}, set()
    for fact in facts:
        prefix = fact.reference.replace(" → ", "") + "_"
        for name, value in fact.data.items():
            key = prefix + name
            if key in values and values[key] != value:
                ambiguous.add(key)
            values[key] = value
    return {k: v for k, v in values.items() if k not in ambiguous}


def matches_value(value, expected, length=False):
    if isinstance(expected, list):
        return (isinstance(value, list) and len(value) == len(expected)
                and all(matches_value(a, b, length) for a, b in zip(value, expected)))
    if type(expected) in (int, float):
        if type(value) not in (int, float):
            return False
        if length:
            return expected - .0005 <= value <= expected + .0005
        return value == expected
    return type(value) is type(expected) and value == expected


def mismatches(submitted, evidence):
    return [key for key, value in submitted.items()
            if key not in evidence or not matches_value(value, evidence[key], key.endswith("_um"))]
