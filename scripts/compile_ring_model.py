#!/usr/bin/env python3
"""Compile a calibrated high-Q ring estimate. No solver is invoked here."""
import argparse
from pathlib import Path

from validate_spec import read_spec
from max_layout.simulation_settings import REPORTS
from max_layout.spec_compiler import compile_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--group-index", type=float, required=True)
    parser.add_argument("--loss-db-cm", type=float, required=True)
    parser.add_argument("--resonance-nm", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        spec = dict(read_spec(args.spec), report=list(REPORTS["ring_model"]), ring_model=dict(
            group_index=args.group_index, loss_db_cm=args.loss_db_cm, resonance_nm=args.resonance_nm))
        source = compile_spec(spec)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(source)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Coupler-only FDTD driver. Q and FSR estimates depend on the supplied calibration.")


if __name__ == "__main__":
    main()
