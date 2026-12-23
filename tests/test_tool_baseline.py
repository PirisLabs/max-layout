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
