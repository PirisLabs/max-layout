#!/usr/bin/env python3
"""Compile one optical grating JSON to standalone Python without starting Lumerical."""
import argparse
from pathlib import Path
import sys

from validate_spec import read_spec
from max_layout.spec_compiler import compile_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".py":
        parser.error("Output must be a .py file")
    try:
        warnings = []
        source = compile_spec(read_spec(args.spec), warnings=warnings)
        for warning in warnings:
            print(warning["path"], warning["message"], file=sys.stderr)
        args.output.write_text(source, encoding="utf-8")
    except (ValueError, OSError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))
    print("Wrote", args.output, "with build-only default. Reports require --run.")


if __name__ == "__main__":
    main()
