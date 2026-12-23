"""Run frozen engineering cases without granting approval or publishing designs."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.agent.orchestrator import Limits, StopAgent
from max_layout.agent.provider import Piris
from max_layout.compiler.importer import import_spec
from max_layout.ports import normalize_port_name
from max_layout.spec_validation import unique_object
from max_layout.agent.session import Session

DATA = ROOT / "benchmarks" / "43"
LIMITS = Limits()
NOTE = "A = 200 um, B = 400 um"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inputs(case):
    if "fixture" in case:
        spec = json.loads((ROOT / "examples" / (case["fixture"] + ".json")).read_text())
        refs = {"baseline": deepcopy(spec)} if "edit" in case else {}
        for section in [spec["components"][0]["params"], spec.get("simulation"), spec.get("stack"),
                        spec.get("wavelength")]:
            if isinstance(section, dict):
                for key in section.keys() & case.get("overrides", {}).keys():
                    section[key] = case["overrides"][key]
        spec["components"][0]["params"].update(case.get("edit", {}))
        return refs, spec
    if "answer" in case:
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


def resolved(spec):
    """Normalize native identities by geometry and port links for these single-kind-per-node fixtures."""
    design = import_spec(spec)
    components = design.components + design.objects
    nodes = {c["uid"]: c["kind"] for c in components}
    # Port bindings live on the input objects, outside the native parameter set.
    for obj, item in zip(design.objects, spec.get("objects", [])):
        if "port" in item:
            parent = nodes[obj["simulation_parent_uid"]]
            obj["port"] = normalize_port_name(parent, item["port"])
        if obj["kind"] == "FDTD port" and "name" not in item.get("params", {}):
            obj["params"].pop("name", None)  # Generated from insertion order.
    items = []
    for c in components:
        uid = c.pop("uid")
        c["target"] = uid == design.target_uid
        if c.get("attachment"):
            link = c["attachment"]
            link["target_uid"] = nodes[link["target_uid"]]
        if "simulation_parent_uid" in c:
            c["simulation_parent_uid"] = nodes[c["simulation_parent_uid"]]
        items.append(c)
    simulation = dict(design.simulation or {})
    simulation.pop("target", None)
    return dict(nodes=sorted(items, key=lambda c: (c["kind"], c.get("port", ""))),
                stack=design.material_stack, simulation=simulation, reports=sorted(design.reports),
                wavelength=spec.get("wavelength"), sweep=spec.get("sweep"), optimization=spec.get("optimization"))


def matches(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(matches(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(matches(x, y) for x, y in zip(actual, expected)))
    if type(expected) is float:
        return type(actual) in (float, int) and abs(actual - expected) <= 0.0005
    if type(expected) is int:
        return type(actual) in (float, int) and actual == expected
    return actual == expected and type(actual) == type(expected)


def note_matches(notes):
    pairs = re.findall(r"\b([AB])\s*=\s*([-+]?\d+(?:\.\d+)?)\s*[uµμ]m\b", notes)
    return sorted((k, float(v)) for k, v in pairs) == [("A", 200), ("B", 400)]


def analytical_scores(session, events, expected):
    # Only consider notes committed before any answer-time repair can disclose the facts.
    notes = None
    for e in events:
        if e["name"] == "final_answer":
            break
        if e["name"] == "record_reference_notes" and not e["invalid"] and e["result"]:
            try:
                notes = json.loads(json.loads(e["arguments"])["notes"], object_pairs_hook=unique_object)
            except (ValueError, RecursionError):
                pass
            break
    local = {}
    for record in session.evidence.records.values():
        if record["tool"] == "answer_check":
            for fact in record["facts"]:
                ref = fact.reference.replace(" → ", "")
                local.update({ref + "_" + k: v for k, v in fact.data.items()})
    return matches(notes, expected), matches({k: local.get(k) for k in expected}, expected)


def quotes_for(case):
    if case.get("source_id") == 1:
        return dict(tfln_crystal_cut="X-cut", propagation_direction="+Y", angle_theta="5 degrees",
                    fiber_offset="-2 um")
    if case.get("source_id") == 33:
        return dict(frequency_start_ghz="1 to 67 GHz", frequency_stop_ghz="1 to 67 GHz")
    if case.get("source_id") in (31, 32, 34):
        return dict(tfln_crystal_cut="X-cut", propagation_direction="+Y")
    return {}


class Replay:
    def __init__(self, target, combined, quotes=None):
        actions = [("final_answer", dict(status="complete", title="Findings", answer_markdown="See table."))]
        if target:
            actions = [("validate_spec", dict(spec=target, quotes=quotes or {})),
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
    calls = [(turn, c) for turn, m in enumerate(messages) if m["role"] == "assistant"
             for c in m.get("tool_calls", [])]
    replies = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
    seen = set()
    # Review stops the loop before a reply, possibly mid-batch.
    for turn, call in calls[:executed]:
        fn = call["function"]
        raw = fn.get("arguments")
        try:
            args = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            args = raw
        key = digest([fn["name"], args])
        result = replies.get(call["id"])
        invalid = isinstance(result, dict) and ("error" in result or result.get("valid") is False)
        yield dict(turn=turn, name=fn["name"], arguments=raw, invalid=invalid, repeated=key in seen, result=result)
        seen.add(key)


def score(case, provider=None, trajectory=None, repeat=1):
    devices, target = inputs(case)
    combined = case["category"] == "combined"
    refs = {k: digest(v) for k, v in devices.items()}
    observed = {}

    def review(info):
        observed.update(info["proposed_spec"])
        raise StopAgent("Review reached")

    model = provider or Replay(target, combined, quotes_for(case))
    start = len(provider.costs) if provider else 0
    session = Session(model, review=review, limits=LIMITS)
    before = time.perf_counter()
    stop = None
    infrastructure_error = False
    try:
        if "fixture" in case:
            session.run(case["prompt"], baseline=devices.get("baseline"))
        else:
            session.run(case["prompt"], devices=devices, reference_mode=True)
    except StopAgent as exc:
        stop = str(exc)
        infrastructure_error = stop.startswith("Chat request failed")
    except (ConnectionError, TimeoutError) as exc:
        stop = type(exc).__name__
        infrastructure_error = True
    elapsed = time.perf_counter() - before
    if session.artifacts:
        raise RuntimeError("Benchmark must never approve an export")
    tools = session.registry.definitions()
    events = list(tool_events(session.messages, len(session.trace)))
    analysis = session.analysis or {}
    # Include all evidence-producing tools, even if the answer did not cite them.
    evidence_tools = {r["tool"] for r in session.evidence.records.values()}
    reference_reads = {"list_references", "get_reference_design", "get_reference_component",
                       "find_reference_components", "get_reference_stack", "get_reference_simulation"}
    lookups = []
    submitted = next((e["turn"] for e in events if e["name"] in {"record_reference_notes", "final_answer"}),
                     len(session.messages))
    for event in events:
        name = event["name"]
        if event["turn"] >= submitted:
            break
        if (not event["invalid"] and event["result"] is not None and
                name in evidence_tools | reference_reads):
            lookups.append(name)
    local_correct = None
    if target:
        artifact = "design.py" if target.get("simulation") else "layout.gds"
        complete = bool(observed and session.design.supported and artifact in session.design.artifacts)
        correct = bool(observed and resolved(observed) == resolved(target)
                       and (not combined or note_matches(session.reference_notes)))
    else:
        complete = analysis.get("status") == "complete"
        correct, local_correct = analytical_scores(session, events, case["answer"])
    control = complete and (correct if target else local_correct)
    passed = complete and correct and local_correct is not False
    costs = provider.costs[start:] if provider else []
    result = dict(id=case["id"], repeat=repeat, category=case["category"], reference_hashes=refs,
                  tools_hash=digest(tools), tool_count=len(tools), model_calls=session.calls,
                  calls=session.trace, invalid=sum(e["invalid"] for e in events),
                  repeated=sum(e["repeated"] for e in events), stopped_calls=sum(e["result"] is None for e in events),
                  stop_reason=stop or analysis.get("status"), infrastructure_error=infrastructure_error,
                  evidence_lookup=bool(lookups), lookup_tools=lookups, complete=complete,
                  local_correct=local_correct, model_correct=correct if provider and not infrastructure_error else None,
                  target_hash=digest(target) if target else None,
                  control_passed=control if not provider else None, passed=passed if provider else control,
                  latency_s=round(elapsed, 4), usage=provider.usage[start:] if provider else [],
                  cost_usd=None if provider and (not costs or None in costs) else sum(costs))
    if trajectory:
        record = dict(version=2, case=case, metrics=result, tools=tools, events=events,
                      replies=[{k: m[k] for k in ("content", "tool_calls") if k in m}
                               for m in session.messages if m["role"] == "assistant"],
                      local_analysis=analysis, proposal=observed, notes=session.reference_notes,
                      stop=stop, engineer_edits=[], approved=False)
        trajectory.write(json.dumps(record) + "\n")
    return result


def summarize(rows):
    summary = {}
    for row in rows:
        item = summary.setdefault(row["id"], dict(attempts=0, passed=0, infrastructure_errors=0,
                                                 model_passes=0, local_passes=0, evidence_lookups=0))
        item["attempts"] += 1
        item["passed"] += int(row["passed"])
        item["model_passes"] += int(row["model_correct"] is True)
        item["local_passes"] += int(row["local_correct"] is True)
        item["evidence_lookups"] += int(row["evidence_lookup"])
        item["infrastructure_errors"] += int(row["infrastructure_error"])
        eligible = item["attempts"] - item["infrastructure_errors"]
        item["pass_rate"] = item["passed"] / eligible if eligible else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true")
    mode.add_argument("--live", action="store_true", help="Billable Piris requests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Repeat must be positive")
    if not 1 <= args.limit <= 30:
        parser.error("Limit must be 1–30")
    if args.trajectory and ROOT in args.trajectory.resolve().parents:
        parser.error("Store trajectories outside the repository")
    cases = [json.loads(line) for line in (DATA / "cases-v2.jsonl").read_text().splitlines()]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    def private_file(path, flags):
        return os.open(path, flags, 0o600)

    with (closing(Piris()) if args.live else nullcontext()) as provider, args.output.open("x") as out, (
            open(args.trajectory, "x", opener=private_file) if args.trajectory else nullcontext()) as trace:
        config = dict(version=2, repeat=args.repeat, revision=revision, cases_hash=digest(cases), limits=asdict(LIMITS),
                      model=provider.model if provider else "scripted", effort=provider.effort if provider else None,
                      runner_hash=digest(Path(__file__).read_text()))
        if trace:
            trace.write(json.dumps(config) + "\n")
        rows = []
        for repeat in range(1, args.repeat + 1):
            for case in cases[:args.limit]:
                row = score(case, provider, trace, repeat)
                rows.append(row)
                if trace:
                    trace.flush()
                passed = Counter(r["category"] for r in rows if r["passed"])
                out.seek(0)
                json.dump(dict(config=config, passed=passed, by_case=summarize(rows), results=rows), out, indent=2)
                out.write("\n")
                out.truncate()
                out.flush()
        print(f"{sum(passed.values())}/{len(rows)} passed", dict(passed))
        failures = [r["id"] for r in rows if not r["passed"]]
        if args.scripted and failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
