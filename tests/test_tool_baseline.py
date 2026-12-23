"""Branch 43 offline controls and independent native preservation checks."""
from collections import Counter
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import runpy

import pytest

from max_layout.agent.references import append_layout
from max_layout.spec_compiler import compile_artifacts

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/tool_baseline.py"))
DATA = runner["DATA"]
CASES = [json.loads(line) for line in (DATA / "cases-v2.jsonl").read_text().splitlines()]


def test_frozen_suite():
    assert len({c["id"] for c in CASES}) == 30
    assert Counter(c["category"] for c in CASES) == dict.fromkeys(
        ("inspection", "comparison", "measurement", "generation", "modification", "combined"), 5)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_reference_replay(case):
    trace = StringIO()
    row = runner["score"](case, trajectory=trace)
    record = json.loads(trace.getvalue())
    assert row["tool_count"] == (13 if "fixture" in case else 40)
    assert row["complete"] and not row["invalid"]
    assert not record["approved"]
    assert [e["name"] for e in record["events"]] == row["calls"]
    if "answer" in case:
        assert record["local_analysis"]["table"]
        assert row["local_correct"] and row["model_correct"] is None
        assert not row["evidence_lookup"]
    assert row["passed"]


def test_invalid_and_repeated_calls():
    messages = []
    for i, raw in enumerate(['{"a":1,"b":2}', '{"b":2, "a":1}', '{']):
        messages.append(dict(role="assistant", tool_calls=[dict(id=i, function=dict(name="bad", arguments=raw))]))
        messages.append(dict(role="tool", tool_call_id=i, content='{"error":"Unknown tool"}'))
    events = list(runner["tool_events"](messages, 3))
    assert all(e["invalid"] for e in events)
    assert [e["repeated"] for e in events] == [False, True, False]


@pytest.mark.parametrize("label", ["A", "B"])
def test_append_preserves_mask_and_remaps_links(label):
    base = json.loads((DATA / "comb.json").read_text())[label]
    base["description"] = "Synthetic mask"
    base["layer_map"]["3"] = "Original labels"
    additions = json.loads(compile_artifacts(json.loads((DATA / "connected.json").read_text()))["project.json"])
    originals = deepcopy((base, additions))
    result = append_layout(base, additions)
    assert (base, additions) == originals
    assert result["components"][:-2] == base["components"]
    assert result["description"] == base["description"]
    assert result["layer_map"]["3"] == "Original labels"
    guide, bend = result["components"][-2:]
    assert guide["uid"] == base["next_uid"] == bend["attachment"]["target_uid"]
    assert bend["uid"] == guide["uid"] + 1
    assert result["next_uid"] == bend["uid"] + 1


@pytest.mark.parametrize("change", ["placement", "notes"])
def test_review_alone_cannot_pass_combined_case(change):
    case = CASES[-1]
    _, target = runner["inputs"](case)
    if change == "placement":
        target["components"][0]["position"]["x"] += 1
    model = runner["Replay"](target, change != "notes")
    model.costs = []
    model.usage = []
    row = runner["score"](case, provider=model)
    assert row["complete"]
    assert not row["model_correct"] and not row["passed"]
    assert row["cost_usd"] is None


def test_resolved_design_equivalence():
    _, spec = runner["inputs"](CASES[-1])
    candidate = deepcopy(spec)
    guide, bend = candidate["components"]
    guide.update(id="guide", orientation_deg=0)
    guide["params"]["layer"] = 1
    bend["connect"]["to"] = "guide.right"
    candidate["components"].reverse()
    assert runner["resolved"](candidate) == runner["resolved"](spec)
    guide["params"]["length"] += 1
    assert runner["resolved"](candidate) != runner["resolved"](spec)
    assert runner["note_matches"]("B = 400 µm, A = 200.0 um")
    assert not runner["note_matches"]("B = 200 µm, A = 400 um")


def mock_model(actions):
    model = runner["Replay"](None, False)
    model.actions = iter(enumerate(actions + [("final_answer", dict(
        status="complete", title="Review", answer_markdown="See results."))]))
    model.costs = []
    model.usage = []
    return model


@pytest.mark.parametrize("value,passed", [(18, True), (19, False), (None, False)])
def test_model_and_recovery_are_independent(monkeypatch, value, passed):
    from max_layout.agent.analysis.reporting import Evidence
    monkeypatch.setattr(Evidence, "table", lambda self, ids: "Different report format")
    actions = [("list_references", {})]
    if value is not None:
        actions.append(("record_reference_notes", dict(notes=json.dumps({"B_ebeam_count": value}))))
    row = runner["score"](CASES[3], mock_model(actions))
    assert row["local_correct"] and row["evidence_lookup"]
    assert row["model_correct"] is passed and row["passed"] is passed


def test_clarification_reason():
    model = mock_model([("request_clarification", dict(questions=["Which mask?"]))])
    row = runner["score"](CASES[0], model)
    assert "Which mask?" in row["stop_reason"] and not row["infrastructure_error"]


def test_repeat_survives_connection_failure(monkeypatch, tmp_path):
    import sys
    from max_layout.agent.orchestrator import StopAgent
    output = tmp_path / "summary.json"

    class MockClient:
        model, effort, costs, usage = "offline", "", [], []
        attempts = 0

        def complete(self, messages, tools, max_tokens):
            self.attempts += 1
            if self.attempts == 1:
                raise StopAgent("Chat request failed (APIConnectionError)")
            return mock_model([]).complete(messages, tools, max_tokens)

        def close(self):
            pass

    monkeypatch.setitem(runner["main"].__globals__, "Piris", MockClient)
    monkeypatch.setattr(sys, "argv", ["runner", "--live", "--repeat", "3", "--limit", "2",
                                     "--output", str(output)])
    runner["main"]()
    report = json.loads(output.read_text())
    assert len(report["results"]) == 6
    assert report["results"][0]["infrastructure_error"]
    first = report["by_case"]["inspection-1"]
    assert first["attempts"] == 3 and first["infrastructure_errors"] == 1
    assert first["pass_rate"] == 0 and first["local_passes"] == 2
    assert report["by_case"]["inspection-2"]["attempts"] == 3


@pytest.mark.parametrize("label,overhang,fraction", [("A", 25, .5), ("B", 43.38, .2201)])
def test_comb_boundary_controls(tmp_path, label, overhang, fraction):
    import gdstk
    from max_layout.gds.build import resolve_and_build
    mask = json.loads((DATA / "comb.json").read_text())[label]
    additions = json.loads((DATA / "fabrication.json").read_text())[label]
    merged = append_layout(mask, additions)
    components = merged["components"][len(mask["components"]):]
    assert len(components) == (5 if label == "A" else 2)
    die = components[0]["params"]
    x, y = die["width"]/2, die["height"]/2
    boundary = gdstk.rectangle((-x, -y), (x, y))
    path = tmp_path / "boundary.gds"
    for item in components[1:]:
        resolve_and_build([item]).write_gds(str(path))
        polygons = gdstk.read_gds(path).top_level()[0].get_polygons()
        outside = gdstk.boolean(polygons, boundary, "not")
        assert sum(p.area() for p in outside)/sum(p.area() for p in polygons) == pytest.approx(fraction, abs=.0001)
        assert max(max(abs(a)-x, abs(b)-y) for p in outside for a, b in p.points) == pytest.approx(overhang, abs=.001)


@pytest.mark.parametrize("index", [4, 9])
def test_original_short_prompt_needs_no_scoring_hints(index):
    original = json.loads((DATA / "cases.jsonl").read_text().splitlines()[index])
    case = dict(CASES[index], prompt=original["prompt"])
    assert runner["score"](case)["local_correct"]


def test_resolved_simulation_ports():
    _, ring = runner["inputs"](CASES[19])
    edited = deepcopy(ring)
    edited["objects"].reverse()
    assert runner["resolved"](edited) == runner["resolved"](ring)
    edited["objects"][0]["port"], edited["objects"][1]["port"] = (
        edited["objects"][1]["port"], edited["objects"][0]["port"])
    assert runner["resolved"](edited) != runner["resolved"](ring)


def inventory_model(tool, args, answer):
    model = mock_model([])
    model.actions = iter(enumerate([
        (tool, args),
        ("final_answer", dict(status="complete", title="Inventory", answer_markdown=answer,
                              evidence_ids=["E1"])),
    ]))
    return model


GROUP = dict(id="B", kind="Boolean geometry", by="operation")
LABELS = ('Reference B contains 16 Boolean geometry records, all on layer 3 (datatype 0). '
          'There are two label types. "label RT_40" has 8 records (uid37–uid44).')


@pytest.mark.parametrize("index,tool,args,answer", [
    (0, "inspect_reference_metadata", dict(id="A"), "The Text / Number component at index 18 is the title."),
    (1, "group_components", GROUP, LABELS),
    (2, "inspect_ebeam_coverage", dict(id="A"), "Reference A contains 18 E-beam coverage objects."),
])
def test_checked_inventory_prose_needs_no_retry(index, tool, args, answer):
    row = runner["score"](CASES[index], inventory_model(tool, args, answer))
    assert row["lookup_tools"] == [tool]
    assert row["complete"] and row["invalid"] == 0
    # Correct prose cannot substitute for the benchmark's structured answer.
    assert not row["model_correct"]


@pytest.mark.parametrize("old,new", [
    ("Reference B", "Reference A"), ("16 Boolean", "8 Boolean"),
    ("layer 3", "layer 4"), ("datatype 0", "datatype 3"),
    ("two label", "three label"), ("8 records", "16 records"),
    ("uid37–uid44", "uid45–uid52"), ("RT_40", "RT_50"),
    ("types.", "types. The length is 16 um."),
])
def test_wrong_inventory_scope_or_value_requires_retry(old, new):
    row = runner["score"](CASES[1], inventory_model("group_components", GROUP, LABELS.replace(old, new)))
    assert row["invalid"] == 1 and not row["complete"]


@pytest.mark.parametrize("timing", ["before", "after", "invalid"])
def test_group_lookup_must_succeed_before_submission(timing):
    notes = ("record_reference_notes", dict(notes=json.dumps(CASES[1]["answer"])))
    lookup = ("group_components", dict(GROUP, id="Z") if timing == "invalid" else GROUP)
    model = mock_model([notes, lookup] if timing == "after" else [lookup, notes])
    row = runner["score"](CASES[1], model)
    assert row["model_correct"]
    assert row["evidence_lookup"] is (timing == "before")


def test_scoped_findings_and_numeric_tolerance():
    from max_layout.agent.analysis.findings import mismatches, parse_findings
    expected = {"A_layer_4_polygons": 0, "B_racetrack_column_3_um": [6782.63479638]}
    assert not mismatches({"B_racetrack_column_3_um": [6782.635]}, expected)
    for bad in [{"A_layer_4_polygons": False}, {"A_layer_5_polygons": 0},
                {"A_racetrack_column_3_um": [6782.635]}, {"B_racetrack_column_3_um": [6782.63]},
                {"B_racetrack_column_3_um": [6782.635, 6782.635]}]:
        assert mismatches(bad, expected)
    assert parse_findings('{"A_label_count": 0, "A_label_count": 1}') == {}


@pytest.mark.parametrize("feedback", [False, True])
def test_scoring_separates_self_correction_and_feedback(feedback):
    case = CASES[4]
    actions = [("record_reference_notes", dict(notes='{"A_cwp_present":false}'))]
    if feedback:
        actions.append(("final_answer", dict(status="complete", title="Inspection", answer_markdown="Checked.")))
    actions.append(("record_reference_notes", dict(notes=json.dumps(case["answer"]))))
    row = runner["score"](case, mock_model(actions))
    assert row["passed"] and not row["first_correct"] and not row["first_pass"]
    assert row["independent_correct"] is not feedback
    assert row["independent_recovery"] is not feedback
    assert row["feedback_recovery"] is (True if feedback else None)
    assert row["assisted_correct"] is (True if feedback else None)


def test_verified_findings_render_local_values_without_numeric_prose():
    case = CASES[13]
    trace = StringIO()
    model = mock_model([])
    model.actions = iter(enumerate([
        ("record_reference_notes", dict(notes='{"B_racetrack_column_3_um":[6782.635,6782.635,6782.635,6782.635]}')),
        ("final_answer", dict(status="complete", title="Column 3", answer_markdown="Length 123 um.\nLengths agree.")),
    ]))
    row = runner["score"](case, model, trace)
    analysis = json.loads(trace.getvalue())["local_analysis"]
    assert row["passed"] and row["numerical_prose_replaced"] and row["invalid"] == 0
    assert "123" not in analysis["answer_markdown"] and "Lengths agree" in analysis["answer_markdown"]
    assert analysis["verified_findings"]["B_racetrack_column_3_um"][0] == pytest.approx(6782.63479638)
    assert "6,782.634796" in analysis["table"]


def test_extra_reports_respect_solver_gate():
    _, straight = runner["inputs"](CASES[16])
    _, ring = runner["inputs"](CASES[19])
    reports = ["transmission", "reflection"]
    compare = runner["design_matches"]
    assert compare(dict(straight, report=reports), straight, allow_extra_reports=True)
    assert not compare(dict(straight, report=reports), straight)
    assert not compare(straight, dict(straight, report=reports), allow_extra_reports=True)
    assert not compare(dict(ring, report=reports), ring, allow_extra_reports=True)


def test_clarifications_and_combined_design_credit():
    model = mock_model([("request_clarification", dict(questions=["Which material stack and signal width?"]))])
    row = runner["score"](CASES[18], model)
    assert row["appropriate_clarification"] and row["accepted_outcome"] and not row["passed"]
    case = CASES[-1]
    _, target = runner["inputs"](case)
    model = runner["Replay"](target, False)
    model.costs, model.usage = [], []
    row = runner["score"](case, model)
    assert row["design_correct"] and not row["comparison_correct"] and not row["passed"]


@pytest.mark.parametrize("change", ["redundant", "matching", "conflict", "retarget", "changed"])
def test_validated_baseline_critical_fields(change):
    from max_layout.agent.evidence import inspect
    from max_layout.spec_validation import SpecValidator
    refs, spec = runner["inputs"](CASES[20])
    prompt = "Change only the straight length to 75 um."
    if change == "matching":
        prompt += " Keep X-cut, propagation +Y."
    if change == "conflict":
        prompt += " Use Z-cut instead."
    if change == "retarget":
        spec["components"][0]["id"] = spec["simulation"]["target"] = "other"
    if change == "changed":
        spec["simulation"]["propagation_direction"] = "-Y"
    quotes = {"simulation.tfln_crystal_cut": "X", "simulation.propagation_direction": "+Y"}
    _, issues, _ = inspect(spec, prompt, [], refs["baseline"], quotes, SpecValidator())
    assert bool(issues) == (change in {"conflict", "retarget", "changed"})


def test_telemetry_aggregation():
    row = runner["score"](CASES[3], mock_model([]))
    row.update(usage=[dict(prompt_tokens=10, completion_tokens=5, reasoning_tokens=3, total_tokens=15)])
    summary = runner["metrics"]([row])
    assert summary["tokens"]["total_tokens"]["reported"] == 15
    assert summary["tokens"]["reasoning_tokens"]["reported"] == 3
    assert summary["cost_usd"] is None
    assert summary["rates"]["model_correct"]["rate"] == 0
    assert summary["rates"]["verification_correct"]["rate"] == 1


def test_replay_stops_at_changed_observation(monkeypatch):
    from max_layout.agent.orchestrator import StopAgent
    monkeypatch.syspath_prepend(str(DATA.parents[1] / "scripts"))
    from replay_tool_baseline import Recorded
    model = Recorded(dict(events=[dict(result={"valid": False})], replies=[dict(content="obsolete")]))
    with pytest.raises(StopAgent, match="fresh model decision"):
        model.complete([dict(role="tool", content='{"valid":true}')], [], 500)
    assert model.diverged and model.index == 0


def test_same_batch_cannot_see_feedback():
    result = runner["stages"]([(1, False), (1, True)], 1)
    assert result["independent_correct"] and not result["first_correct"]
    assert result["assisted_correct"] is None


def test_frequency_conflict_is_not_inherited():
    from max_layout.agent.evidence import inspect
    from max_layout.spec_validation import SpecValidator
    _, spec = runner["inputs"](CASES[18])
    _, issues, _ = inspect(spec, "Change the sweep to 2 to 40 GHz.", [], spec, {}, SpecValidator())
    assert {issue["path"] for issue in issues} == {"simulation.frequency_start_ghz", "simulation.frequency_stop_ghz"}


def test_bulk_ebeam_summary_survives_wrong_page_and_separates_roles():
    from max_layout.agent.analysis.comparison import Comparison
    from max_layout.agent.analysis.inspection import Inspection
    devices, _ = runner["inputs"](CASES[6])
    tools = Inspection(Comparison(devices, None))

    def compare(start):
        return tools.compare_nested_fields(["A", "B"], "E-beam multipass",
                                           ["manual_field_order"], start, 16)["comparisons"]["B"]

    first, last, past = compare(1), compare(17), compare(19)
    assert first["page"]["next_start"] == 17 and last["page"]["next_start"] is None
    assert past["changes"] == [] and "start=1" in past["page"]["hint"]
    assert first["by_role"] == last["by_role"] == past["by_role"]
    roles = past["by_role"]
    assert roles["device"] == dict(matched=16, bounds_checked=16, bounds_changed=0,
                                    manual_field_order_changed=16, manual_field_offsets_changed=0)
    assert roles["global markers"]["matched"] == roles["mask title"]["matched"] == 1
    devices["B"]["components"][18]["params"]["explicit_fields"] = []
    devices["B"]["components"][19]["params"]["explicit_fields"][0]["bounds"][0] += 1
    changed = compare(1)["by_role"]["device"]
    assert changed["bounds_checked"] == 15 and changed["bounds_changed"] == 1


def test_default_port_names_preserve_binding_and_custom_names():
    _, ring = runner["inputs"](CASES[19])
    explicit = deepcopy(ring)
    for port in explicit["objects"]:
        port["params"]["name"] = f"opt_{port['params']['order']}"
    assert runner["design_matches"](explicit, ring, allow_extra_reports=True)
    explicit["objects"].reverse()
    assert runner["design_matches"](explicit, ring)
    explicit["objects"][0]["params"]["name"] = "custom"
    assert not runner["design_matches"](explicit, ring)


@pytest.mark.parametrize("question,accepted", [
    ("Which conductor metal and conductivity?", True),
    ("The 1 mm length is noted. Are terminations needed?", True),
    ("What is the frequency range and material stack?", False),
    ("Which mask title?", False),
])
def test_cpw_clarification_scope(question, accepted):
    questions = ["Which signal width and gap?", question]
    row = runner["score"](CASES[18], mock_model([("request_clarification", dict(questions=questions))]))
    assert row["appropriate_clarification"] is accepted
    assert row["accepted_outcome"] is accepted
    assert not row["passed"] and not row["complete"]


def test_select_only_failed_cases(tmp_path, monkeypatch):
    import sys
    output = tmp_path / "three.json"
    ids = ["comparison-2", "generation-4", "generation-5"]
    monkeypatch.setattr(sys, "argv", ["runner", "--scripted", "--output", str(output)] +
                        [arg for name in ids for arg in ("--case", name)])
    runner["main"]()
    report = json.loads(output.read_text())
    assert report["config"]["case_ids"] == ids
    assert [r["id"] for r in report["results"]] == ids


def test_one_bulk_call_supplies_all_requested_device_evidence():
    case = CASES[6]

    class Bulk:
        costs, usage = [], []

        def complete(self, messages, tools, max_tokens):
            if len(messages) == 2:
                name = "compare_nested_fields"
                args = dict(references=["A", "B"], kind="E-beam multipass",
                            fields=["manual_field_order"], start=19, count=16)
            elif len(messages) == 4:
                summary = json.loads(messages[-1]["content"])["comparisons"]["B"]["by_role"]["device"]
                name = "record_reference_notes"
                args = dict(notes=json.dumps({key: summary[key.removeprefix("AB_device_")] for key in case["answer"]}))
            else:
                name = "final_answer"
                args = dict(title="Coverage", answer_markdown="Bounds agree. Order differs.", status="complete")
            return dict(role="assistant", tool_calls=[dict(id=str(len(messages)), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

    row = runner["score"](case, Bulk())
    assert row["passed"] and row["first_pass"] and row["model_calls"] == 3
    assert row["lookup_tools"] == ["compare_nested_fields"]
