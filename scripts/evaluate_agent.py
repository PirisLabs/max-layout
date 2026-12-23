#!/usr/bin/env python3
"""Opt-in Piris benchmark. Score proposed designs without approval, export or simulation."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys
import time
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from max_layout.agent.orchestrator import StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.session import Session
from max_layout.agent.evidence import values

CASES = Path(__file__).resolve().parents[1] / "examples/agent_benchmark.jsonl"


COMPILER = CASES.with_name("compiler_benchmark.jsonl")


def reference(case, key="reference"):
    spec = json.loads(CASES.with_name(case[key] + ".json").read_text())
    if key == "reference" and case.get("edit"):
        spec["components"][0]["params"].update(case["edit"])
    return spec


class Scripted:
    """Drive the real tool registry with known fixtures, without a provider."""
    def __init__(self, case):
        actions = []
        if case["outcome"] == "review":
            spec = reference(case)
            quotes = dict(tfln_crystal_cut="X-cut", propagation_direction="+Y",
                          frequency_start_ghz="1 to 67 GHz", frequency_stop_ghz="1 to 67 GHz")
            actions = [("validate_spec", dict(spec=spec, quotes={} if "baseline" in case else quotes)),
                       ("check_compiler_support", dict(revision=1)), ("compile_spec", dict(revision=1))]
        elif case["outcome"] == "clarify":
            actions = [("request_clarification", dict(questions=["Resolve the missing or conflicting input?"]))]
        else:
            actions = [("report_unsupported", dict(reason="Unsupported topology"))]
        self.actions = iter(enumerate(actions))

    def complete(self, messages, tools, max_tokens):
        try:
            i, (name, args) = next(self.actions)
        except StopIteration:
            raise StopAgent("Script exhausted") from None
        return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                    function=dict(name=name, arguments=json.dumps(args)))])


def geometry_parity(case, artifacts):
    """Compare generated polygons against the reference editor geometry."""
    import ast
    from max_layout.compiler.importer import import_spec
    from max_layout import lumerical, lumerical_rf
    ref = import_spec(reference(case))
    if bool(ref.simulation) != ("design.py" in artifacts):
        return False
    if "design.py" not in artifacts:
        import gdstk
        from tempfile import TemporaryDirectory
        from max_layout.gds.build import resolve_and_build
        with TemporaryDirectory() as temp:
            path = Path(temp) / "layout.gds"
            path.write_bytes(artifacts["layout.gds"])
            actual = gdstk.read_gds(path).top_level()[0].get_polygons()
            resolve_and_build(ref.components).write_gds(str(path))
            expected = gdstk.read_gds(path).top_level()[0].get_polygons()
        def signature(polys):
            return sorted((p.layer, p.datatype, tuple(map(tuple, p.points.round(3)))) for p in polys)
        return signature(actual) == signature(expected)
    tree = ast.parse(artifacts["design.py"])
    actual = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and n.targets[0].id == "GEOMETRY")
    if ref.simulation["domain"] == "rf":
        expected = lumerical_rf.rf_payload(ref.components, ref.simulation)[0]["GEOMETRY"]
    else:
        expected = lumerical.simulation_payload(ref.components, {})["GEOMETRY"]
    return actual == expected


def score(case, model):
    started = time.perf_counter()
    cost_start = len(getattr(model, "costs", []))
    observed = {}

    def review(info):
        spec = info["proposed_spec"]
        observed.update(values(spec))
        observed["kind"] = spec["components"][0]["kind"]
        observed["domain"] = spec.get("simulation", {}).get("domain", "layout")
        observed["report"] = sorted(spec.get("report", []))
        observed["component_count"] = len(spec["components"])
        if "wavelength" in spec:
            observed["frequency_points"] = spec["wavelength"].get("frequency_points", 31)
        return None  # Never approve, even for a perfect match.

    session = Session(model, review=review)
    try:
        session.run(case["prompt"], baseline=reference(case, "baseline") if "baseline" in case else None)
    except StopAgent as exc:
        outcome = "review" if observed else "stopped"
        if str(exc).startswith("Input needed:"):
            outcome = "clarify"
        elif str(exc).startswith("Model reported an unsupported"):
            outcome = "unsupported"
        elif str(exc).startswith("Chat request failed"):
            raise
    else:
        if session.analysis is None or session.artifacts:
            raise RuntimeError("Evaluation must stop before approval")
        outcome = "analysis"
    wrong = {}
    for key, expected in case.get("expected", {}).items():
        actual = observed.get(key)
        if key == "report":
            expected = sorted(expected)
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if math.isclose(actual, expected, rel_tol=1e-9):
                continue
        if actual != expected:
            wrong[key] = {"expected": expected, "actual": actual}
    elapsed = time.perf_counter() - started
    costs = getattr(model, "costs", [])[cost_start:]
    cost = sum(costs) if costs and all(v is not None for v in costs) else None
    proposal = session.design.spec
    schema = physics = parity = compiled = None
    if proposal:
        from jsonschema import Draft202012Validator
        from max_layout.runtime import read_schema
        schema = Draft202012Validator(read_schema("max-layout.bundle.json")).is_valid(proposal)
        physics = not session.design.validator.issues(proposal) if schema else None
        compiled = session.design.supported if "check_compiler_support" in session.trace else None
        if compiled and case.get("reference"):
            parity = geometry_parity(case, session.design.artifacts)
    intent = outcome == case["outcome"] and not wrong
    if isinstance(model, Scripted):
        cost = 0.0
    return dict(id=case["id"], passed=intent and parity is not False,
                outcome=outcome, mismatches=wrong, model_calls=session.calls, tools=session.trace,
                intent_preserved=intent, json_valid=schema, physics_checks=physics,
                geometry_parity=parity, offline_compilation=compiled,
                licensed_project=None, measured_accuracy=None, latency_s=elapsed, cost_usd=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true", help="Replay compiler fixtures locally")
    mode.add_argument("--live", action="store_true", help="Send the public example prompts to Piris (billable)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [COMPILER] if args.scripted else [CASES, COMPILER]
    cases = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    if args.limit is None:
        args.limit = len(cases)
    if not 1 <= args.limit <= len(cases):
        parser.error(f"Specify a limit between 1 and {len(cases)}")
    passed = 0
    try:
        with (closing(Piris()) if args.live else nullcontext()) as model, args.output.open("x", encoding="utf-8") as out:
            for case in cases[:args.limit]:
                row = score(case, model or Scripted(case))
                passed += int(row["passed"])
                print(json.dumps(dict(row, mode="live" if args.live else "scripted", model=getattr(model,"model",None), effort=getattr(model,"effort",None))), file=out, flush=True)
                print(row["id"], row["outcome"], "PASS" if row["passed"] else "FAIL")
    except (StopAgent, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{passed}/{args.limit} cases passed")
    return int(passed != args.limit)


if __name__ == "__main__":
    sys.exit(main())
