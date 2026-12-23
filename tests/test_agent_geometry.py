import json
import math
from pathlib import Path

import pytest

from max_layout.agent.analysis.comparison import Comparison
from max_layout.agent.analysis.geometry import Geometry
from max_layout.agent.session import Session
from max_layout.spec_validation import SpecValidator


def geometry(*items):
    device = {"spec_version": 1, "components": list(items)}
    return Geometry(Comparison({"A": device}, SpecValidator()))


def test_gds_inspection_with_empty_and_occupied_layers():
    g = geometry({"kind": "Straight", "params": {"length": 100, "width": 2}})
    rows = g.inspect_layers("A", [1, 4, 5, 9])["layers"]
    assert [r["polygon_count"] for r in rows] == [1, 0, 0, 0]
    assert rows[0]["datatypes"] == [0]
    assert g.get_bounding_box("A", [1])["width_um"] == pytest.approx(100)
    assert g.get_bounding_box("A", [4])["status"] == "empty"
    assert g.measure_geometry("A")["groups"][0]["summed_area_um2"] == pytest.approx(200)
    assert len(g.cache) == 1


def test_build_failure_is_not_layer_absence(monkeypatch):
    g = geometry({"kind": "Straight"})

    def fail(_):
        raise ValueError("worker timeout")

    monkeypatch.setattr(g, "build", fail)
    with pytest.raises(ValueError, match="Geometry unavailable"):
        g.inspect_layers("A", [4])
    result = g.compare_geometry(["A"])["A"]
    assert result["status"] == "unavailable" and "occupancy" not in result


def test_paths_and_explicit_links():
    g = geometry({"kind": "CPW bend", "params": {"R_eff": 500, "bend_angle_deg": -90}},
                 {"kind": "Symmetric CPW taper", "params": {"end_straight_length": 10,
                  "taper_length": 500, "middle_straight_length": 200}},
                 {"kind": "Feedline"})
    assert g.measure_path_length("A", "CPW bend")["items"][0]["geometric_length_um"] == pytest.approx(250*math.pi)
    assert g.measure_path_length("A", "Symmetric CPW taper")["items"][0]["geometric_length_um"] == 1220
    assert g.measure_path_length("A", "Feedline")["items"][0]["status"] == "unavailable"
    assert g.measure_path_length("A", "CPW")["total"] == 0
    spec = json.loads((Path(__file__).resolve().parents[1] / "examples/connected_layout.json").read_text())
    assert geometry(*spec["components"]).inspect_connections("A")["items"][0]["link"]["to"] == "guide.right"


def test_native_resource_limit_and_boolean_groups():
    component = dict(kind="Boolean geometry", uid=1, x=0, y=0, mirrored=False, orientation_deg=0,
                     attachment=None, params=dict(layer=4, datatype=0, operation="test",
                                                  polygons=[[[0, 0], [0, 10], [10, 10]]]))
    base = {"format": "photonic-layout-native", "components": [component]}
    bad = dict(base, components=[dict(component, kind="Tapered CPW", params=dict(length=1e9))])
    g = Geometry(Comparison({"A": base, "B": bad}, SpecValidator()))
    assert g.inspect_polygon_groups("A")["items"][0]["polygons"] == 1
    # The existing GDS builder canonicalizes Boolean records to the WG layer.
    wg, rf = g.inspect_layers("A", [1, 4])["layers"]
    assert wg["polygon_count"] == 1
    assert rf["explicit_primary_layer_records"] == 1 and rf["polygon_count"] == 0
    cpw = geometry({"kind": "CPW"})
    assert cpw.inspect_layers("A", [4])["layers"][0]["polygon_count"] > 0
    incomplete = dict(base, components=[dict(component, kind="CPW", params={})])
    missing = Geometry(Comparison({"A": incomplete}, SpecValidator()))
    assert missing.measure_path_length("A", "CPW")["items"][0]["status"] == "unavailable"
    with pytest.raises(ValueError, match="limit|budget"):
        g.inspect_layers("B")


def test_model_can_compare_then_finish_without_review():
    inputs = {k: {"spec_version": 1, "components": [{"kind": "Straight"}]} for k in "AB"}

    class Model:
        def complete(self, messages, tools, max_tokens):
            index = len(messages)//2
            if index == 2:
                assert json.loads(messages[-1]["content"])["comparisons"]["B"]["matched"] == 1
            if index == 3:
                assert all(r["bounds"]["status"] == "empty" for r in json.loads(messages[-1]["content"]).values())
            name, args = [("compare_components", dict(references=["A", "B"], kind="Straight", parameters=["length"])),
                          ("compare_geometry", dict(references=["A", "B"], layers=[4, 5, 9])),
                          ("final_answer", dict(title="Comparison", status="complete",
                                                answer_markdown="No polygons on the checked RF layers."))][index-1]
            return dict(role="assistant", tool_calls=[dict(id=str(index), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

    session = Session(Model())
    assert session.run("Compare layouts", devices=inputs, reference_mode=True) == {}
    assert session.analysis["status"] == "complete"
