import json
from pathlib import Path

import pytest

from max_layout.agent.tools import Design

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tfln_grating_coupler.json"


def test_discovery_and_strict_arguments():
    tools = Design().registry
    assert "Grating coupler" in tools.execute("list_components", '{"search":"grating"}')
    assert "pitch" in tools.execute("get_component_schema", '{"kind":"Grating coupler"}')["parameters"]["Grating coupler"]
    assert "TFLN on SiO2" in tools.execute("list_material_stacks", "{}")
    assert "box_thickness_um" in tools.execute("get_material_stack", '{"preset":"TFLN on SiO2"}')["stack"]["overrides"]
    assert "fdtd" in tools.execute("get_simulation_schema", '{"domain":"optical"}')
    assert "rf" in tools.execute("get_simulation_schema", '{"domain":"rf","kind":"CPW"}')
    for name, args in [("shell", "{}"), ("list_components", '{"path":"."}'),
                       ("validate_spec", '{"spec":{},"spec":{}}'), ("validate_spec", '{"spec":{"x":NaN}}')]:
        with pytest.raises(ValueError):
            tools.execute(name, args)


def test_revision_and_support():
    design = Design()
    spec = json.loads(EXAMPLE.read_text())
    assert design.validate_spec(spec)["valid"]
    assert design.check_compiler_support(1)["supported"]
    spec["sweep"] = [{"parameter": "pitch", "values": [.7, .8]}]
    assert "sweep" not in design.spec
    assert design.validate_spec(spec)["valid"]
    assert not design.check_compiler_support(2)["supported"]
    assert not design.supported
    with pytest.raises(ValueError):
        design.require_valid(1)
    assert not design.validate_spec({})["valid"]
    with pytest.raises(ValueError):
        design.require_valid(3)
