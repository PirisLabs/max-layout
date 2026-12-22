"""Resolve JSON into native component records without constructing a UI."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ..constants import DEFAULT_COMPONENT_VALUES
from ..gds.build import canonicalize_layers
from ..geometry.rf_taper import synchronize_rf_taper_points
from ..ports import normalize_port_name
from ..simulation_components import ComponentFactory
from ..simulation_settings import resolve_stack
from ..spec_validation import SpecValidator, connection_budget


@dataclass
class ResolvedDesign:
    components: list[dict]
    objects: list[dict]
    uids: dict[str, int]
    material_stack: list[dict]
    simulation: dict | None
    target_uid: int | None
    reports: list[str]
    warnings: list[dict]


def _instantiate(factory, item, placement):
    component = factory.make_component(item["kind"], placement["x"], placement["y"])
    component.update(orientation_deg=placement["orientation_deg"], mirrored=item.get("mirrored", False))
    supplied = deepcopy(item.get("params", {}))
    params = component["params"]
    params.update(supplied)
    if item["kind"] in ("Photonic test block", "RF test block"):
        family = "rf" if item["kind"] == "RF test block" else "photonic"
        base = family + "_base_params"
        source = params[family + "_component_kind"]
        params[base] = {**deepcopy(DEFAULT_COMPONENT_VALUES[source]), **params[base]}
        if family == "photonic" and "primary_sweep_parameter" not in supplied:
            params["primary_sweep_parameter"] = params["sweep_parameters"][0]
    synchronize_rf_taper_points(component)
    factory.components.append(component)
    return component


def import_spec(spec, *, validator=None):
    """Use the validator's solved transforms and retain attachments for native rebuilds."""
    validator = validator or SpecValidator()
    placements, warnings = [], []
    issues = validator.issues(spec, warnings=warnings, placements=placements)
    if issues:
        raise ValueError("\n".join(f"{i['path']}: {i['message']}" for i in issues))
    items = spec["components"]
    schemas = {(i, "components"): validator.defs["components__" + validator.entries[item["kind"]]["id"]]
               for i, item in enumerate(items)}

    def reject(path, message, code):
        raise ValueError(f"{path}: {message}")

    # Isolated components also reach the native geometry routines during export.
    connection_budget(items, range(len(items)), schemas, reject, scope="Imported")
    factory = ComponentFactory()
    components = [_instantiate(factory, item, placement) for item, placement in zip(items, placements)]
    canonicalize_layers(components)
    by_id = {item["id"]: c for item, c in zip(items, components) if "id" in item}
    for i, (item, c) in enumerate(zip(items, components)):
        for name, value in item.get("params", {}).items():
            if name.endswith("_base_params") and isinstance(value, dict):
                continue  # Partial overrides have already been expanded.
            if c["params"].get(name) != value:
                raise ValueError(f"components[{i}].params.{name} is fixed by the builder to {c['params'].get(name)!r}")
        if "connect" in item:
            link = item["connect"]
            parent, _, port = link["to"].rpartition(".")
            target = by_id[parent]
            c["attachment"] = dict(target_uid=target["uid"],
                                   target_port=normalize_port_name(target["kind"], port),
                                   own_port=normalize_port_name(c["kind"], link["port"]))
            if "orientation_deg" in item and (item["orientation_deg"] - c["orientation_deg"]) % 360:
                raise ValueError(f"components[{i}].orientation_deg conflicts with connection")
    sim = deepcopy(spec.get("simulation"))
    target = None
    if sim:
        target = by_id[sim["target"]] if "target" in sim else components[0]
    objects = []
    for item in spec.get("objects", []):
        placement = dict(item.get("position", {"x": 0, "y": 0}), orientation_deg=item.get("orientation_deg", 0))
        obj = _instantiate(factory, item, placement)
        parent = by_id[item["parent"]] if "parent" in item else components[0] if len(items) == 1 else None
        if parent:
            obj["simulation_parent_uid"] = parent["uid"]
        objects.append(obj)
        if "id" in item:
            by_id[item["id"]] = obj
    return ResolvedDesign(components, objects, {k: c["uid"] for k, c in by_id.items()},
                          resolve_stack(spec.get("stack", [])), sim, target["uid"] if target else None,
                          list(spec.get("report", [])), warnings)
