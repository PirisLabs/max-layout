"""Run frozen engineering cases without granting approval or publishing designs."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.agent.orchestrator import Limits, StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.session import Session

DATA = ROOT / "benchmarks" / "43"
LIMITS = Limits()
NOTE = "A = 200 um, B = 400 um"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inputs(case):
    if isinstance(case["expected"], list):
        return json.loads((DATA / "comb.json").read_text()), None
    a = json.loads((DATA / "connected.json").read_text())
    devices = {"A": a}
    if case["category"] == "combined":
        devices["B"] = deepcopy(a)
        devices["B"]["components"][0]["params"]["length"] = 400
    target = deepcopy(a)
    guide, bend = target["components"]
    d = case["expected"]
    guide.update(id="A1", position=dict(x=d["x"], y=d["y"]))
    guide["params"].update(length=d["length"], width=d["width"])
    bend.update(id="A2")
    bend["connect"]["to"] = "A1.right"
    bend["params"].update(width=d["width"], bend_angle_deg=d["bend_angle_deg"])
    return devices, target


class Replay:
    def __init__(self, target, combined):
        actions = [("final_answer", dict(status="complete", title="Findings", answer_markdown="See table."))]
        if target:
            actions = [("validate_spec", dict(spec=target, quotes={})),
                       ("check_compiler_support", dict(revision=1)), ("compile_spec", dict(revision=1))]
            if combined:
                actions.insert(0, ("record_reference_notes", dict(notes=NOTE)))
        self.actions = iter(enumerate(actions))

    def complete(self, messages, tools, max_tokens):
        action = next(self.actions, None)
        if action is None:
            raise StopAgent("Replay exhausted")
        i, (name, args) = action
        return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                    function=dict(name=name, arguments=json.dumps(args)))])


def tool_events(messages, executed):
    calls = [c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    replies = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
    seen = set()
    # Review stops the loop before a reply, possibly mid-batch.
    for call in calls[:executed]:
        fn = call["function"]
        raw = fn.get("arguments")
        try:
            args = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            args = raw
        key = digest([fn["name"], args])
        result = replies.get(call["id"])
        invalid = isinstance(result, dict) and ("error" in result or result.get("valid") is False)
        yield dict(name=fn["name"], arguments=raw, invalid=invalid, repeated=key in seen, result=result)
        seen.add(key)


def score(case, provider=None, trajectory=None):
    devices, target = inputs(case)
    combined = case["category"] == "combined"
    refs = {k: digest(v) for k, v in devices.items()}
    observed = {}

    def review(info):
        observed.update(info["proposed_spec"])
        raise StopAgent("Review reached")

    model = provider or Replay(target, combined)
    start = len(provider.costs) if provider else 0
    session = Session(model, review=review, limits=LIMITS)
    before = time.perf_counter()
    stop = None
    try:
        session.run(case["prompt"], devices=devices, reference_mode=True)
    except StopAgent as exc:
        stop = str(exc)
        if stop.startswith("Chat request failed"):
            raise
    elapsed = time.perf_counter() - before
    if session.artifacts:
        raise RuntimeError("Benchmark must never approve an export")
    tools = session.registry.definitions()
    events = list(tool_events(session.messages, len(session.trace)))
    analysis = session.analysis or {}
    if target:
        complete = bool(observed and session.design.supported and "layout.gds" in session.design.artifacts)
        candidate = deepcopy(observed)
        if case["category"] == "generation" and len(candidate.get("components", [])) == 2:
            guide, bend = candidate["components"]
            if guide.get("id") and bend.get("connect", {}).get("to") == guide["id"] + ".right":
                guide["id"], bend["id"], bend["connect"]["to"] = "A1", "A2", "A1.right"
        correct = candidate == target and (not combined or NOTE in session.reference_notes)
    else:
        complete = analysis.get("status") == "complete"
        correct = all(row + " |" in analysis.get("table", "") for row in case["expected"])
    costs = provider.costs[start:] if provider else []
    result = dict(id=case["id"], category=case["category"], reference_hashes=refs,
                  tools_hash=digest(tools), tool_count=len(tools), model_calls=session.calls,
                  calls=session.trace, invalid=sum(e["invalid"] for e in events),
                  repeated=sum(e["repeated"] for e in events), stopped_calls=sum(e["result"] is None for e in events),
                  complete=complete, correct=correct, passed=complete and correct,
                  latency_s=round(elapsed, 4), usage=provider.usage[start:] if provider else [],
                  cost_usd=None if provider and (not costs or None in costs) else sum(costs))
    if trajectory:
        record = dict(version=1, case=case, metrics=result, tools=tools, events=events,
                      replies=[{k: m[k] for k in ("content", "tool_calls") if k in m}
                               for m in session.messages if m["role"] == "assistant"],
                      local_analysis=analysis, proposal=observed, notes=session.reference_notes,
                      stop=stop, engineer_edits=[], approved=False)
        trajectory.write(json.dumps(record) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true")
    mode.add_argument("--live", action="store_true", help="Billable Piris requests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.limit <= 30:
        parser.error("Limit must be 1–30")
    if args.trajectory and ROOT in args.trajectory.resolve().parents:
        parser.error("Store trajectories outside the repository")
    cases = [json.loads(line) for line in (DATA / "cases.jsonl").read_text().splitlines()]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    def private_file(path, flags):
        return os.open(path, flags, 0o600)

    with (closing(Piris()) if args.live else nullcontext()) as provider, args.output.open("x") as out, (
            open(args.trajectory, "x", opener=private_file) if args.trajectory else nullcontext()) as trace:
        config = dict(version=1, revision=revision, cases_hash=digest(cases), limits=asdict(LIMITS),
                      model=provider.model if provider else "scripted", effort=provider.effort if provider else None,
                      runner_hash=digest(Path(__file__).read_text()))
        if trace:
            trace.write(json.dumps(config) + "\n")
        rows = []
        for case in cases[:args.limit]:
            rows.append(score(case, provider, trace))
            if trace:
                trace.flush()
            passed = Counter(r["category"] for r in rows if r["passed"])
            out.seek(0)
            json.dump(dict(config=config, passed=passed, results=rows), out, indent=2)
            out.write("\n")
            out.truncate()
            out.flush()
        print(f"{sum(passed.values())}/{len(rows)} passed", dict(passed))
        failures = [r["id"] for r in rows if not r["passed"]]
        if args.scripted and set(failures) - {"inspection-5", "comparison-5"}:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
