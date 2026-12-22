#!/usr/bin/env python3
"""Compile a layout or supported optical design offline without starting Lumerical."""
import argparse
import json
from pathlib import Path
import sys

from validate_spec import read_spec
from max_layout.compiler.artifacts import save_artifacts
from max_layout.compiler.dispatcher import native_project
from max_layout.spec_compiler import compile_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("-o", "--output", type=Path, help="Standalone Python file (.py)")
    destination.add_argument("--output-dir", type=Path, help="New directory for all compiled files")
    destination.add_argument("--project", type=Path, help="New native Max Layout project (.json)")
    args = parser.parse_args()
    if args.project and args.project.suffix != ".json":
        parser.error("Native project must be a .json file")
    if args.output and args.output.suffix != ".py":
        parser.error("Output must be a .py file")
    try:
        warnings = []
        spec = read_spec(args.spec)
        if not args.output_dir and ("sweep" in spec or "optimization" in spec):
            parser.error("Use --output-dir to keep the experiment notebook and workload")
        if args.project:
            project = native_project(spec, warnings=warnings)
            text = json.dumps(project, allow_nan=False, indent=2)
            with args.project.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
            print("Wrote", args.project)
        else:
            files = compile_artifacts(spec, warnings=warnings)
        for warning in warnings:
            print(warning["path"], warning["message"], file=sys.stderr)
        if args.project:
            return
        if args.output_dir:
            files["design.json"] = json.dumps(spec, allow_nan=False, indent=2) + "\n"
            save_artifacts(args.output_dir, files)
            print("Wrote", ", ".join(sorted(files)), "in", args.output_dir)
        else:
            source = files["design.py"] if "design.py" in files else files["layout.py"]
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(source)
            print("Wrote", args.output)
    except (ValueError, OSError, RecursionError, ArithmeticError, RuntimeError, SyntaxError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
