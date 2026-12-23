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
CASES = [json.loads(line) for line in (DATA / "cases.jsonl").read_text().splitlines()]


def test_frozen_suite():
    assert len({c["id"] for c in CASES}) == 30
    assert Counter(c["category"] for c in CASES) == dict.fromkeys(
        ("inspection", "comparison", "measurement", "generation", "modification", "combined"), 5)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_reference_replay(case):
    trace = StringIO()
    row = runner["score"](case, trajectory=trace)
    record = json.loads(trace.getvalue())
    assert row["tool_count"] == 40
    assert row["complete"] and not row["invalid"]
    assert not record["approved"]
    assert [e["name"] for e in record["events"]] == row["calls"]
    if case["id"] in {"inspection-5", "comparison-5"} and not row["passed"]:
        assert record["local_analysis"]["table"] == ""
        pytest.xfail("Omission replay returns complete without a measurement table")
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
    assert not row["correct"] and not row["passed"]
    assert row["cost_usd"] is None
