from copy import deepcopy
import json
from pathlib import Path

import pytest

from max_layout.agent.analysis.comparison import Comparison
from max_layout.agent.registry import Registry
from max_layout.spec_validation import SpecValidator


def native(items):
    return dict(format="photonic-layout-native", components=items)


def row(uid, x, length=10):
    return dict(kind="Straight", uid=uid, x=x, y=0, params=dict(length=length))


def test_matching_ambiguity_and_explicit_override():
    a = native([row(1, 0), row(2, 0)])
    b = native([row(2, 5), row(1, 5)])
    c = Comparison({"A": a, "B": b}, SpecValidator())
    result = c.diff_references(["A", "B"])["comparisons"]["B"]
    assert result["matched"] == 0 and result["ambiguous_records"] == 4
    placements = c.compare_placements(["A", "B"], mapping=[[1, 2], [2, 1]])["comparisons"]["B"]
    assert placements["placement_changes"] == 2
    with pytest.raises(ValueError):
        c.diff_references(["A", "B"], mapping=[[1, 1], [1, 2]])


def test_multi_reference_changes_and_label_removal():
    rows = [row(i+1, i, 10 if i < 8 else 12) for i in range(16)]
    labels = [dict(kind="Boolean geometry", uid=100+i, x=0, y=0,
                   params=dict(operation="RT_40" if i < 8 else "RT_50")) for i in range(16)]
    b = deepcopy(rows)
    b[0]["params"]["geometry_field_adjacency"] = {}
    b[1]["mirrored"] = True
    c = Comparison({"A": native(rows+labels), "B": native(b), "C": native(rows)}, SpecValidator())
    registry = Registry()
    c.register(registry)
    report = registry.execute("diff_references", '{"references":["A","B","C"],"count":16}')
    for diff in report["comparisons"].values():
        assert diff["removed"] == 16
        assert [e["before"]["uid"] for e in diff["events"]] == list(range(100, 116))
    assert report["comparisons"]["B"]["effective_changes"] == 0
    assert report["comparisons"]["B"]["placement_changes"] == 1
    assert c.diff_references(["A", "B"], start=17)["comparisons"]["B"]["events"][0]["changes"] == {
        "metadata": ["geometry_field_adjacency"]}
    stats = c.compare_components(["A", "B"], "Straight", ["length", "width"])["summaries"]["A"]
    assert stats["parameters"]["length"]["values"] == [{"value": 10, "count": 8}, {"value": 12, "count": 8}]
    assert stats["parameters"]["width"]["explicit"] == 0


def test_connected_placements_and_default_vs_declared():
    a = json.loads((Path(__file__).resolve().parents[1] / "examples/connected_layout.json").read_text())
    b = deepcopy(a)
    b["components"][0]["params"]["length"] += 10
    c = Comparison({"A": a, "B": b}, SpecValidator())
    result = c.compare_placements(["A", "B"])["comparisons"]["B"]
    assert result["placement_changes"] == 1
    assert result["events"][0]["before"]["id"] == "turn"


def test_settings_diff_distinguishes_missing_and_equal():
    a = json.loads((Path(__file__).resolve().parents[1] / "examples/straight_fdtd.json").read_text())
    b = deepcopy(a)
    b["wavelength"]["frequency_points"] += 10
    comparison = Comparison({"A": a, "B": b, "C": native([])}, SpecValidator())
    assert comparison.compare_stacks(["A", "B", "C"])["changed_fields"] == {"B": [], "C": None}
    assert comparison.compare_simulations(["A", "B"])["changed_fields"] == {"B": ["wavelength"]}
