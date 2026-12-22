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


def test_capability_tool_distinguishes_gui_and_standalone_export():
    design = Design()
    discover = design.get_component_capabilities
    straight = discover("Straight")
    assert straight["capabilities"]["automatic_ports"]
    assert straight["compiler"]["optical"] == "offline_verified"
    assert not straight["compiler"]["licensed_project_verified"]
    assert discover("Grating coupler")["compiler"]["optical"] == "offline_verified"
    with pytest.raises(ValueError):
        discover("unknown")
    spec = json.loads(EXAMPLE.read_text())
    spec.pop("report")
    spec["components"][0].update(kind="Straight", params={})
    assert design.validate_spec(spec)["valid"]
    result = design.check_compiler_support(1)
    assert result["supported"] and "design.py" in design.artifacts
    assert discover("Ring")["compiler"]["optical"] == "unsupported"


def test_rf_simulation_never_falls_back_to_layout():
    design = Design()
    spec = dict(spec_version=1, components=[dict(kind="CPW")], simulation=dict(domain="rf"))
    assert design.validate_spec(spec)["valid"]
    result = design.check_compiler_support(1)
    assert not result["supported"] and "rf" in result["reason"]
