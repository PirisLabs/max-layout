import json
from copy import deepcopy

import pytest

from max_layout.agent.analysis.comparison import Comparison
from max_layout.agent.analysis.inspection import Inspection
from max_layout.agent.registry import Registry


def test_metadata_and_coverage():
    items = [dict(kind="Text / Number", uid=4, params={"text": "Test mask"}),
             dict(kind="E-beam multipass", uid=5, coverage_source_uids=[4], params={}),
             dict(kind="E-beam multipass", uid=6, design_metadata={"geometry_role": "device_ebeam_coverage"},
                  params={"explicit_fields": [{"bounds": [1, 2, 3, 4]}], "manual_field_order": {"f": 2}})]
    data = dict(format="photonic-layout-native", components=items,
                packing={"feedline_total_length_um": 123, "source_comb": "/private/path"})
    other = deepcopy(data)
    other["components"][2]["params"]["manual_field_order"]["f"] = 1
    tools = Inspection(Comparison({"A": data, "B": other}, None))
    meta = tools.inspect_reference_metadata("A")
    assert meta["titles"][0]["text"] == "Test mask" and "private" not in json.dumps(meta)
    assert tools.inspect_ebeam_coverage("A")["roles"] == {"text coverage": 1, "device": 1}
    assert tools.group_components("A", "kind")["total"] == 3
    diff = tools.compare_nested_fields(["A", "B"], "E-beam multipass", ["manual_field_order", "explicit_fields"])
    assert diff["comparisons"]["B"]["changes"][0]["fields"] == ["manual_field_order"]
    registry = Registry()
    tools.register(registry)
    with pytest.raises(ValueError):
        registry.execute("inspect_component_fields", '{"id":"A","index":1,"fields":["polygons"]}')
