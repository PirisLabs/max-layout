import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from max_layout.spec_compiler import compile_artifacts, compile_payload

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


@pytest.mark.parametrize("kind", ["Linear edge coupler", "Exponential edge coupler", "Ring + feedline"])
def test_exposed_endpoints(kind):
    s = example("ring_bus")
    s["components"][0].update(kind=kind, params={})
    if "edge" in kind:
        for obj, name in zip(s["objects"], ["tip", "waveguide_end"]):
            obj["port"] = name
    payload = compile_payload(s)
    assert len(payload["PORTS"]) == 2
    assert all(p["parent_component_uid"] == 1 for p in payload["PORTS"])
    s["objects"][1]["port"] = s["objects"][0]["port"]
    with pytest.raises(ValueError, match="duplicate"):
        compile_artifacts(s)


def test_joined_scope():
    s = example("straight_fdtd")
    s["components"] = example("connected_layout")["components"]
    s["simulation"]["target"] = "guide"
    assert [p["parent_port_name"] for p in compile_payload(s)["PORTS"]] == ["left", "end"]
    del s["components"][1]["connect"]
    with pytest.raises(ValueError, match="Disconnected"):
        compile_artifacts(s)
