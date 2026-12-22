"""Compile a calibrated high-Q ring estimate. No solver is invoked here."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from max_layout.compiler.ring_model import compile_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--group-index", type=float, required=True)
    parser.add_argument("--loss-db-cm", type=float, required=True)
    parser.add_argument("--resonance-nm", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source = compile_model(json.loads(args.spec.read_text()), args.group_index,
                               args.loss_db_cm, args.resonance_nm)
        with args.output.open("x") as out:
            out.write(source)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Coupler-only FDTD driver. Ring estimates assume negligible coupler excess loss and reflection.")


if __name__ == "__main__":
    main()
