"""Evaluate optical proposals in disposable directories without approving exports."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from max_layout.agent.orchestrator import StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.session import Session
from max_layout.compiler.artifacts import save_artifacts
from max_layout.spec_compiler import compile_payload, compile_spec
from test_agent_evaluation import Replay, validate, finish
from test_optical_pipeline import DEVICES, case, verify_offline_driver
from verify_export import verify
import optical_cases


def differences(spec, reference, *, compare_scenes=False):
    wrong = []
    if Counter(c["kind"] for c in spec["components"]) != Counter(c["kind"] for c in reference["components"]):
        return ["component"]
    if sorted(spec.get("report", [])) != sorted(reference.get("report", [])):
        wrong.append("report")
    if spec.get("simulation", {}).get("domain") != "optical":
        return wrong + ["simulation"]
    expected = compile_payload(reference)
    actual = compile_payload(spec)
    for payload in (expected, actual):
        settings = payload["SETTINGS"]
        midpoint = (settings["wavelength_start_um"] + settings["wavelength_stop_um"]) / 2
        if math.isclose(settings.get("target_wavelength_um", midpoint), midpoint, rel_tol=1e-12):
            settings.pop("target_wavelength_um", None)
    # Bidirectional resolves from the endpoint at build time. Only defer
    # direction when the recorded FDTD scenes will also be compared.
    if len(reference["components"]) == 1 and reference["components"][0]["kind"] == "Ring + feedline":
        for payload in (expected, actual):
            ports = payload["PORTS"]
            names = [port["name"] for port in ports]
            if len(set(names)) != len(names) or not all(names):
                return wrong + ["PORTS"]
            deferred = {"name", "dir"} if compare_scenes else {"name"}
            payload["PORTS"] = [{k: v for k, v in port.items() if k not in deferred} for port in ports]
            payload.pop("PORTS_JSON", None)
    # Source JSON preserves explicitly stated defaults. Compare resolved
    # geometry, ports, settings and stack instead of that provenance.
    return wrong + [key for key in expected if key not in
                    ("SOURCE_COMPONENTS_JSON", "EXPORT_WARNINGS", "EXPORT_SCOPE_LABEL")
                    and expected[key] != actual[key]]


def attempt(device, model, row):
    extended = device in optical_cases.FILES
    prompt, reference, quotes = optical_cases.load_case(device) if extended else case(device)
    if extended:
        row["filename"] = optical_cases.FILES[device].name
        row["expected"] = "build" if reference else ("clarify" if int(device) < 47 else "reject")
    if model is None:
        model = (Replay(validate(reference, quotes), *finish(1)) if reference
                 else Replay(optical_cases.scripted_stop(device)))
    proposal = {}

    def review(info):
        proposal.update(info["proposed_spec"])
        return None  # Never authorize a user export.

    session = Session(model, review=review)
    row["stage"] = "agent"
    try:
        session.run(prompt)
    except StopAgent as exc:
        reason = str(exc)
        if not proposal or reason != "Cancelled":
            status = "stopped"
            if reason.startswith("Chat request failed"):
                status = "infrastructure_error"
            elif reason.startswith("Input needed:"):
                status = "clarification"
            if reference is None and optical_cases.correct_stop(device, reason):
                status = "passed"
            row.update(status=status, reason=reason)
            return
    else:
        raise RuntimeError("Benchmark unexpectedly passed the review gate")
    finally:
        row.update(calls=session.calls, tools=session.trace, draft=session.design.spec)

    row["stage"] = "intent"
    if reference is None:
        row.update(status="mismatch", reason="Reached review despite missing or invalid input")
        return
    wrong = differences(proposal, reference, compare_scenes=extended)
    # For explicit versus automatic route ports, compare the actual FDTD
    # objects below. Never disregard a geometry, settings or report change.
    if extended and len(reference["components"]) > 1:
        wrong = [key for key in wrong if key not in {"PORTS", "PORTS_JSON", "EXPORTED_COMPONENTS"}]
    if wrong:
        row.update(status="mismatch", reason=", ".join(wrong))
        return
    row["stage"] = "export"
    artifacts = session.design.artifacts
    if set(artifacts) != {"design.py", "project.json"}:
        row.update(status="mismatch", reason="Expected only a build-only optical driver and project")
        return
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / device
        save_artifacts(out, {**artifacts, "design.json": json.dumps(proposal)}, verify=verify)
        row["stage"] = "offline_driver"
        if extended:
            scene = optical_cases.inspect_build(out, proposal, compile_payload(proposal))
            expected_dir = Path(tmp) / "reference"
            expected_dir.mkdir()
            (expected_dir / "design.py").write_text(compile_spec(reference))
            expected_scene = optical_cases.inspect_build(expected_dir, reference, compile_payload(reference))
            left = optical_cases.normalized_scene(scene)
            right = optical_cases.normalized_scene(expected_scene)
            changed = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
            if changed:
                row.update(status="mismatch", reason="Recorded scene differs: " + ", ".join(changed))
                return
            row.update(status="passed", reason="Verified editor round trip and inspection scene")
            return
        verify_offline_driver(out, proposal, compile_payload(reference))
    row.update(status="passed", reason="Verified both recorded scenes and synthetic reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Use the configured billable Piris endpoint")
    mode.add_argument("--scripted", action="store_true", help="Replay local fixtures")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--suite", choices=["baseline", "optical-50"], default="baseline")
    parser.add_argument("--case", action="append", help="Baseline name or two-digit optical-50 number")
    parser.add_argument("--output", required=True, type=Path, help="New JSON Lines file")
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error("Use Python without optimization and a positive repeat count")
    available = optical_cases.FILES if args.suite == "optical-50" else DEVICES
    if args.suite == "optical-50" and set(available) != {f"{n:02}" for n in range(1, 51)}:
        parser.error("Incomplete optical-50 prompt set")
    devices = list(dict.fromkeys(args.case or available))
    if set(devices) - set(available):
        parser.error("Unknown case for " + args.suite)
    counts = {device: Counter() for device in devices}
    with (closing(Piris()) if args.live else nullcontext()) as model, args.output.open("x") as log:
        for index in range(1, args.repeat + 1):
            for device in devices:
                row = dict(case=device, repeat=index, stage="setup", model=getattr(model, "model", "scripted"),
                           mode="live" if args.live else "scripted")
                try:
                    attempt(device, model, row)
                except Exception as exc:
                    row.update(status="failed", reason=str(exc) or type(exc).__name__,
                               traceback=traceback.format_exc())
                print(json.dumps(row), file=log, flush=True)
                counts[device][row["status"]] += 1
                print(index, device, row["status"], row["stage"], flush=True)
    for device, results in counts.items():
        print(f"{device}: {results['passed']}/{args.repeat} passed {dict(results)}")
    print(f"Total: {sum(c['passed'] for c in counts.values())}/{len(devices) * args.repeat} passed")
    return int(any(c["passed"] != args.repeat for c in counts.values()))


if __name__ == "__main__":
    sys.exit(main())
