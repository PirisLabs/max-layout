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
from max_layout.agent.analysis.findings import fact_values, mismatches, parse_findings
from max_layout.agent.orchestrator import Limits, StopAgent
from max_layout.agent.provider import Piris
from max_layout.compiler.importer import import_spec
from max_layout.ports import normalize_port_name
from max_layout.compiler.optical import compile_payload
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
        if obj["kind"] == "FDTD port":
            # An omitted name is assigned by insertion order. Score port identity
            # by endpoint and order, retaining explicit non-default names.
            params = obj["params"]
            if "name" not in item.get("params", {}) or params["name"] == f"opt_{params['order']}":
                params.pop("name", None)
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


def design_matches(candidate, target, *, allow_extra_reports=False):
    try:
        return compare_designs(candidate, target, allow_extra_reports=allow_extra_reports)
    except (ValueError, ArithmeticError):
        # Some schema-valid proposals still fail the importer or solver cost gate.
        return False


def compare_designs(candidate, target, *, allow_extra_reports):
    """Only allow postprocessing that leaves the actual optical solve unchanged."""
    if not candidate:
        return False
    left, right = resolved(candidate), resolved(target)
    extra = set(left["reports"]) - set(right["reports"])
    if extra:
        if (not allow_extra_reports or right["simulation"].get("domain") != "optical"
                or not set(right["reports"]).issubset(left["reports"])):
            return False
        left["reports"] = right["reports"]
        if left != right:
            return False
        actual = compile_payload(candidate, import_spec(candidate))
        expected = compile_payload(target, import_spec(target))
        # Source serialization includes user IDs. Compare the actual solve inputs.
        keys = ("SETTINGS", "MATERIAL_STACK", "BOUNDING_BOX_UM", "GEOMETRY", "PORTS",
                "FIBER_GEOMETRIES", "GAUSSIAN_SOURCES", "MONITORS")
        return all(actual[k] == expected[k] for k in keys)
    return left == right


def appropriate_clarification(case, events):
    """The CPW prompt leaves geometry, stack and evaluation frequency unspecified."""
    if (case.get("source_id") != 33 or "default" in case["prompt"].lower()
            or not events or events[-1]["name"] != "request_clarification"):
        return False
    if events[-1]["result"] is not None:
        return False
    questions = json.loads(events[-1]["arguments"])["questions"]
    missing = (r"\b(?:signal|ground|widths?|gaps?|stack|materials?|metals?|conductors?|conductivity|"
               r"terminations?|open[- /]short|target frequency|evaluation frequency)\b")
    supplied = (r"\b(?:line length|frequency range|start frequency|stop frequency|frequency band|"
                r"how long|what length|which length|confirm (?:the )?length)\b")
    return all(re.search(missing, q, re.I) and not re.search(supplied, q, re.I)
               for q in questions)


def note_matches(notes):
    pairs = re.findall(r"\b([AB])\s*=\s*([-+]?\d+(?:\.\d+)?)\s*[uµμ]m\b", notes)
    return sorted((k, float(v)) for k, v in pairs) == [("A", 200), ("B", 400)]


def stages(attempts, feedback):
    """A second call in one assistant message cannot use feedback from its sibling."""
    independent = [ok for turn, ok in attempts if feedback is None or turn <= feedback]
    assisted = [ok for turn, ok in attempts if feedback is not None and turn > feedback]
    return dict(first_correct=independent[0] if independent else False,
                independent_correct=independent[-1] if independent else False,
                assisted_correct=assisted[-1] if assisted else None,
                final_correct=attempts[-1][1] if attempts else False)


def analytical_scores(session, events, expected):
    feedback = next((e["turn"] for e in events if e["name"] == "final_answer" and e["invalid"]), None)
    attempts = []
    for event in events:
        if event["name"] != "record_reference_notes":
            continue
        notes = {}
        if not event["invalid"] and event["result"]:
            notes = parse_findings(json.loads(event["arguments"])["notes"])
        attempts.append((event["turn"], notes.keys() == expected.keys() and not mismatches(notes, expected)))
    local = fact_values(fact for record in session.evidence.records.values()
                        if record["tool"] == "answer_check" for fact in record["facts"])
    return dict(**stages(attempts, feedback), local_correct=not mismatches(expected, local))


def design_scores(case, target, events, observed, notes):
    combined = case["category"] == "combined"
    extras = case["category"] == "generation"
    # Score submitted drafts independently from reaching review. Failed compilation
    # still blocks end-to-end success even if the proposed geometry is correct.
    attempts = []
    latest_notes = ""
    feedback = None
    for event in events:
        if event["name"] == "record_reference_notes" and not event["invalid"] and event["result"]:
            latest_notes = json.loads(event["arguments"])["notes"]
        if event["name"] == "validate_spec":
            if feedback is None:
                feedback = event["turn"]
            valid = (event["result"] or {}).get("valid", False)
            ok = valid and design_matches(json.loads(event["arguments"])["spec"], target,
                                          allow_extra_reports=extras)
            attempts.append((event["turn"], ok and (not combined or note_matches(latest_notes))))
    design = design_matches(observed, target, allow_extra_reports=extras)
    scores = stages(attempts, feedback)
    scores["final_correct"] = design and (not combined or note_matches(notes))
    return dict(design_correct=design, comparison_correct=note_matches(notes) if combined else None,
                **scores, local_correct=None)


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
    if target:
        artifact = "design.py" if target.get("simulation") else "layout.gds"
        complete = bool(observed and session.design.supported and artifact in session.design.artifacts)
        scores = design_scores(case, target, events, observed, session.reference_notes)
    else:
        complete = analysis.get("status") == "complete"
        scores = analytical_scores(session, events, case["answer"])
    correct = scores["final_correct"]
    local_correct = scores["local_correct"]
    control = complete and (correct if target else local_correct)
    passed = complete and correct and local_correct is not False
    clarification = bool(stop and stop.startswith("Input needed:") and appropriate_clarification(case, events))
    costs = provider.costs[start:] if provider else []
    cost = sum(costs) if None not in costs and len(costs) == session.calls else None
    usage = provider.usage[start:] if provider else []
    reasons = getattr(provider, "finish_reasons", [])[start:]
    if not provider or infrastructure_error:
        for key in ("first_correct", "independent_correct", "assisted_correct", "final_correct"):
            scores[key] = None
    feedback_recovery = (scores["assisted_correct"] if scores["independent_correct"] is False
                         and scores["assisted_correct"] is not None else None)
    independent_recovery = (scores["independent_correct"] if scores["first_correct"] is False else None)
    category = "review" if observed else analysis.get("status", "stopped")
    if infrastructure_error:
        category = "infrastructure"
    elif reasons and reasons[-1] == "length":
        category = "truncated"
    elif stop == "Model refusal":
        category = "refused"
    elif stop and stop.startswith("Input needed:"):
        category = "clarification"
    if infrastructure_error or not provider:
        first_pass = None
    else:
        first_pass = bool(scores["first_correct"] and passed and not session.rejected_batches and not any(
            e["invalid"] or (isinstance(e["result"], dict) and e["result"].get("supported") is False)
            for e in events))
    result = dict(id=case["id"], repeat=repeat, category=case["category"], reference_hashes=refs,
                  tools_hash=digest(tools), tool_count=len(tools), model_calls=session.calls,
                  calls=session.trace, rejected_batches=session.rejected_batches, invalid=sum(e["invalid"] for e in events),
                  repeated=sum(e["repeated"] for e in events), stopped_calls=sum(e["result"] is None for e in events),
                  stop_reason=stop or analysis.get("status"), infrastructure_error=infrastructure_error,
                  evidence_lookup=bool(lookups), lookup_tools=lookups, complete=complete,
                  first_pass=first_pass, **scores, model_correct=scores["final_correct"], outcome=category,
                  independent_recovery=independent_recovery, feedback_recovery=feedback_recovery,
                  appropriate_clarification=clarification, accepted_outcome=passed or clarification if provider else None,
                  verification_correct=local_correct if session.answer_check and session.answer_check.checked else None,
                  numerical_prose_replaced=analysis.get("replaced_numerical_prose", False),
                  target_hash=digest(target) if target else None,
                  control_passed=control if not provider else None, passed=passed if provider else control,
                  latency_s=round(elapsed, 4), usage=usage, finish_reasons=reasons,
                  cost_usd=cost if provider else 0)
    if trajectory:
        record = dict(version=3, case=case, metrics=result, tools=tools, events=events,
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


def metrics(rows):
    rates = {}
    eligible = [r for r in rows if not r["infrastructure_error"]]
    for key in ("passed", "accepted_outcome", "complete", "model_correct", "design_correct",
                "comparison_correct", "verification_correct", "first_pass", "first_correct", "independent_correct",
                "assisted_correct", "independent_recovery", "feedback_recovery", "evidence_lookup"):
        values = [r[key] for r in eligible if r.get(key) is not None
                  and (key != "evidence_lookup" or bool(r["reference_hashes"].get("A")))]
        rates[key] = dict(successes=sum(values), eligible=len(values),
                          rate=sum(values)/len(values) if values else None)
    usage = [u for r in rows for u in r["usage"]]
    tokens = {}
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        reported = [u[key] for u in usage if u.get(key) is not None]
        tokens[key] = dict(reported=sum(reported) if reported else None, responses=len(reported))
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    return dict(rates=rates, tokens=tokens, finish_reasons=Counter(
                    reason or "missing" for r in rows for reason in r["finish_reasons"]),
                model_calls=sum(r["model_calls"] for r in rows),
                latency_s=round(sum(r["latency_s"] for r in rows), 4),
                cost_usd=sum(costs) if len(costs) == len(rows) else None,
                cost_sessions=len(costs), outcomes=Counter(r["outcome"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true")
    mode.add_argument("--live", action="store_true", help="Billable Piris requests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=30)
    selection.add_argument("--case", action="append", help="Run only this case ID. Repeat for multiple cases.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Repeat must be positive")
    if not 1 <= args.limit <= 30:
        parser.error("Limit must be 1–30")
    if args.trajectory and ROOT in args.trajectory.resolve().parents:
        parser.error("Store trajectories outside the repository")
    cases = [json.loads(line) for line in (DATA / "cases-v2.jsonl").read_text().splitlines()]
    selected = cases[:args.limit]
    if args.case:
        unknown = set(args.case) - {c["id"] for c in cases}
        if unknown:
            parser.error("Unknown cases: " + ", ".join(sorted(unknown)))
        selected = [c for c in cases if c["id"] in args.case]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    def private_file(path, flags):
        return os.open(path, flags, 0o600)

    with (closing(Piris()) if args.live else nullcontext()) as provider, args.output.open("x") as out, (
            open(args.trajectory, "x", opener=private_file) if args.trajectory else nullcontext()) as trace:
        config = dict(version=3, repeat=args.repeat, revision=revision, cases_hash=digest(cases), limits=asdict(LIMITS),
                      model=provider.model if provider else "scripted", effort=provider.effort if provider else None,
                      runner_hash=digest(Path(__file__).read_text()), case_ids=[c["id"] for c in selected])
        if trace:
            trace.write(json.dumps(config) + "\n")
        rows = []
        for repeat in range(1, args.repeat + 1):
            for case in selected:
                row = score(case, provider, trace, repeat)
                rows.append(row)
                if trace:
                    trace.flush()
                passed = Counter(r["category"] for r in rows if r["passed"])
                out.seek(0)
                json.dump(dict(config=config, passed=passed, by_case=summarize(rows), metrics=metrics(rows), results=rows), out, indent=2)
                out.write("\n")
                out.truncate()
                out.flush()
        print(f"{sum(passed.values())}/{len(rows)} passed", dict(passed))
        failures = [r["id"] for r in rows if not r["passed"]]
        if args.scripted and failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
