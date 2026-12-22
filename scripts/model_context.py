#!/usr/bin/env python3
"""Print concise discovery data or selected parameter guidance, never a validation bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.parameter_metadata import visible_catalog
from max_layout.simulation_settings import STACK_ALIASES, STACK_OVERRIDES


def context(kinds=(), *, stack=None, rf_kind=None, sections=(), directory=ROOT / "schema"):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    if not any((kinds, stack, rf_kind, sections)):
        # Ports and monitors are building blocks for a simulation, not targets.
        entries = {e["kind"]: e for e in read("catalog.json")["entries"]}
        return {kind: {
            "description": description,
            "simulation": "setup_object" if entries[kind]["category"] == "simulation"
                          else entries[kind]["capabilities"]["status"],
        } for kind, description in visible_catalog().items()}
    if rf_kind and (stack or sections):
        raise ValueError("Select RF or optical simulation settings for one request")
    result = {}
    if kinds:
        paths = {e["kind"]: e["schema"] for e in read("catalog.json")["entries"] if e["visible"]}
        result["parameters"] = {}
        for kind in kinds:
            if kind not in paths:
                raise ValueError(f"Unknown or hidden component {kind}")
            result["parameters"][kind] = read(paths[kind])["properties"]["params"]["properties"]
    if stack:
        schema = read("simulation/stack.schema.json")
        key = STACK_ALIASES.get(stack, stack)
        if key not in schema["x-presets"]:
            raise ValueError(f"Unknown stack preset {stack}")
        rows = schema["x-presets"][key]
        override_fields = schema["oneOf"][2]["properties"]
        result["stack"] = {
            "preset": stack,
            "layers": rows,
            "overrides": {k: override_fields[k] for k, (names, _) in STACK_OVERRIDES.items()
                          if any(row["name"] in names for row in rows)},
        }
    if rf_kind:
        rf = read("simulation/rf.schema.json")
        if rf_kind not in rf["x-defaults-by-kind"]:
            raise ValueError(f"No RF solver for {rf_kind}")
        result["rf"] = {"domain": "rf", **rf["x-defaults-by-kind"][rf_kind]}
    for section in sections:
        if section not in ("fdtd", "wavelength", "sweep"):
            raise ValueError(f"Unsupported section {section}")
        result[section] = read(f"simulation/{section}.schema.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", action="append", default=[])
    parser.add_argument("--stack")
    parser.add_argument("--rf-kind")
    parser.add_argument("--section", choices=("fdtd", "wavelength", "sweep"), action="append", default=[])
    args = parser.parse_args()
    try:
        data = context(args.kind, stack=args.stack, rf_kind=args.rf_kind, sections=args.section)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
