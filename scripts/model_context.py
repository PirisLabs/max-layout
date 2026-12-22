#!/usr/bin/env python3
"""Print concise discovery data or selected parameter guidance, never a validation bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.model_context import context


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
