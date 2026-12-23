"""Evaluate optical proposals in disposable directories without approving exports."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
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
from max_layout.spec_compiler import compile_payload
from test_agent_evaluation import Replay, validate, finish
from test_optical_pipeline import DEVICES, case, verify_offline_driver
from verify_export import verify


def differences(spec, reference):
    wrong = []
    if len(spec["components"]) != 1 or spec["components"][0]["kind"] != reference["components"][0]["kind"]:
        return ["component"]
    if sorted(spec.get("report", [])) != sorted(reference["report"]):
        wrong.append("report")
    if spec.get("simulation", {}).get("domain") != "optical":
        return wrong + ["simulation"]
    expected = compile_payload(reference)
    actual = compile_payload(spec)
    # Source JSON preserves explicitly stated defaults. Compare resolved
    # geometry, ports, settings and stack instead of that provenance.
    return wrong + [key for key in expected if key not in
                    ("SOURCE_COMPONENTS_JSON", "EXPORT_WARNINGS", "EXPORT_SCOPE_LABEL")
                    and expected[key] != actual[key]]


def attempt(device, model, row):
    prompt, reference, quotes = case(device)
    if model is None:
        model = Replay(validate(reference, quotes), *finish(1))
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
            row.update(status=status, reason=reason)
            return
    else:
        raise RuntimeError("Benchmark unexpectedly passed the review gate")
    finally:
        row.update(calls=session.calls, tools=session.trace, draft=session.design.spec)

    row["stage"] = "intent"
    wrong = differences(proposal, reference)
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
        verify_offline_driver(out, proposal, compile_payload(reference))
    row.update(status="passed", reason="Verified both recorded scenes and synthetic reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Use the configured billable Piris endpoint")
    mode.add_argument("--scripted", action="store_true", help="Replay local fixtures")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--case", choices=DEVICES, action="append")
    parser.add_argument("--output", required=True, type=Path, help="New JSON Lines file")
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error("Use Python without optimization and a positive repeat count")
    devices = list(dict.fromkeys(args.case or DEVICES))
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
    return int(any(c["passed"] != args.repeat for c in counts.values()))


if __name__ == "__main__":
    sys.exit(main())
