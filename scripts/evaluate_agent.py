#!/usr/bin/env python3
"""Opt-in Piris benchmark. Score proposed designs without approval, export or simulation."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from max_layout.agent.orchestrator import StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.session import Session
from max_layout.agent.evidence import values

CASES = Path(__file__).resolve().parents[1] / "examples/agent_benchmark.jsonl"


def score(case, model):
    observed = {}

    def review(info):
        spec = info["proposed_spec"]
        observed.update(values(spec))
        observed["kind"] = spec["components"][0]["kind"]
        observed["frequency_points"] = spec["wavelength"].get("frequency_points", 31)
        return None  # Never approve, even for a perfect match.

    # Observe the proposed spec at the first confirmation and stop without
    # pretending to be a human who verified any citation.
    session = Session(model, review=review,
                      confirm=lambda row: review({"proposed_spec": session.design.spec}))
    try:
        session.run(case["prompt"])
    except StopAgent as exc:
        outcome = "review" if observed else "stopped"
        if str(exc).startswith("Input needed:"):
            outcome = "clarify"
        elif str(exc).startswith("Model reported an unsupported"):
            outcome = "unsupported"
        elif str(exc).startswith("Chat request failed"):
            raise
    else:
        raise RuntimeError("Evaluation must stop before approval")
    wrong = {}
    for key, expected in case.get("expected", {}).items():
        actual = observed.get(key)
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if math.isclose(actual, expected, rel_tol=1e-9):
                continue
        if actual != expected:
            wrong[key] = {"expected": expected, "actual": actual}
    return dict(id=case["id"], passed=outcome == case["outcome"] and not wrong,
                outcome=outcome, mismatches=wrong, model_calls=session.calls, tools=session.trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send the public example prompts to Piris (billable)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    if args.limit is None:
        args.limit = len(cases)
    if not args.live or not 1 <= args.limit <= len(cases):
        parser.error(f"Specify --live and a limit between 1 and {len(cases)}")
    passed = 0
    try:
        with closing(Piris()) as model, args.output.open("x", encoding="utf-8") as out:
            for case in cases[:args.limit]:
                row = score(case, model)
                passed += int(row["passed"])
                print(json.dumps(dict(row, model=model.model, effort=model.effort)), file=out, flush=True)
                print(row["id"], row["outcome"], "PASS" if row["passed"] else "FAIL")
    except (StopAgent, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{passed}/{args.limit} cases passed")
    return int(passed != args.limit)


if __name__ == "__main__":
    sys.exit(main())
