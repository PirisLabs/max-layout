from copy import deepcopy
import pytest

from max_layout.compiler.importer import import_spec
from max_layout.ports import component_global_ports
from max_layout.spec_validation import SpecValidator


def test_factory_coverage_and_default_isolation():
    validator = SpecValidator()
    assert len(validator.entries) == 78
    for kind, entry in validator.entries.items():
        spec = dict(spec_version=1, components=[dict(kind=kind)])
        obj = entry["category"] == "simulation"
        if obj:
            spec.update(objects=spec["components"], components=[dict(kind="Straight")])
        first = import_spec(spec, validator=validator)
        component = (first.objects if obj else first.components)[0]
        assert component["kind"] == kind
        second = import_spec(spec, validator=validator)
        assert second == first
        component["params"]["extra"] = 1
        assert second != first


def test_connections_forward_references_and_parent_mapping():
    spec = dict(spec_version=1, components=[
        dict(id="b", kind="Straight", mirrored=True, connect=dict(port="input", to="a.output")),
        dict(id="a", kind="Straight", position=dict(x=20, y=10), orientation_deg=90)],
        objects=[dict(id="p", kind="FDTD port", parent="b"), dict(kind="FDTD port", parent="a")])
    original = deepcopy(spec)
    design = import_spec(spec)
    assert spec == original and design.uids == {"b": 1, "a": 2, "p": 3}
    b, a = design.components
    assert b["mirrored"] and b["orientation_deg"] == 90
    assert b["attachment"]["target_uid"] == a["uid"]
    assert component_global_ports(b)["left"]["center"] == pytest.approx(component_global_ports(a)["right"]["center"])
    assert [o["simulation_parent_uid"] for o in design.objects] == [1, 2]
    assert [o["params"]["name"] for o in design.objects] == ["opt_1", "opt_2"]


def test_rejects_silent_overrides_and_extreme_unconnected_inputs():
    for params, error in [({"layer": 600}, "layer"), ({"length": 1e9}, "limit")]:
        with pytest.raises(ValueError, match=error):
            import_spec(dict(spec_version=1, components=[dict(kind="Straight", params=params)]))


@pytest.mark.parametrize("port,expect_warning", [("left", False), ("right", True)])
def test_taper_endpoint_width_warning(port, expect_warning):
    spec = dict(spec_version=1, components=[
        dict(id="a", kind="Straight", params=dict(width=1.2)),
        dict(id="b", kind="Taper", params=dict(width_start=1.2, width_end=3),
             connect=dict(port=port, to="a.output"))])
    warnings = import_spec(spec).warnings
    assert bool([w for w in warnings if w["code"] == "width_mismatch"]) == expect_warning


def test_different_straight_widths_are_nonblocking():
    design = import_spec(dict(spec_version=1, components=[
        dict(id="a", kind="Straight", params=dict(width=1.2)),
        dict(kind="Straight", params=dict(width=3), connect=dict(port="input", to="a.right"))]))
    message = next(w["message"] for w in design.warnings if w["code"] == "width_mismatch")
    assert "1.2 µm" in message and "3 µm" in message
