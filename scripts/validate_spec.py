#!/usr/bin/env python3
"""Offline checks for model output. No solver execution or approval is implied."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from max_layout.spec_validation import SpecValidator, unique_object


def read_spec(path, *, limit_mb=2):
    with path.open("rb") as f:
        raw = f.read(limit_mb * 1_000_000 + 1)
    if len(raw) > limit_mb * 1_000_000:
        raise ValueError(f"Spec exceeds the {limit_mb} MB input limit")
    return json.loads(raw, object_pairs_hook=unique_object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--project", action="store_true", help="Check native project.json structure and UID links")
    args = parser.parse_args()
    warnings = []
    try:
        spec = read_spec(args.spec)
        if args.project:
            from max_layout.compiler.project import validate_project
            validate_project(spec)
            issues = []
        else:
            issues = SpecValidator().issues(spec, warnings=warnings)
    except (ValueError, OSError, RecursionError, OverflowError) as exc:
        issues = [dict(path="$", code="invalid", message=str(exc))]
    print(json.dumps({"status": "blocked" if issues else "checks_passed", "issues": issues, "warnings": warnings}, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
