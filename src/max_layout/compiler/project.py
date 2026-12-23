"""Render a validated engineering spec in the editor's native project format."""
from __future__ import annotations

from copy import deepcopy

from jsonschema import Draft202012Validator

from ..constants import LAYER_NAME_MAP, edge_coupler_layer_name_map, edge_coupler_total_count
from ..runtime import read_schema
from ..spec_validation import check_numbers


def validate_project(project):
    """Check the native envelope and identity links independently of model inputs."""
    check_numbers(project)
    if isinstance(project, dict) and "spec_version" in project:
        raise ValueError("Expected a native project.json. Validate engineering design.json without --project.")
    error = next(Draft202012Validator(read_schema("project.schema.json")).iter_errors(project), None)
    if error:
        raise ValueError(f"Native project {error.json_path}: {error.message}")
    components = project["components"]
    ids = {item["uid"] for item in components}
    if len(ids) != len(components):
        raise ValueError("Native project contains duplicate component UIDs")
    if project["next_uid"] <= max(ids, default=0):
        raise ValueError("Native project next_uid must exceed all component UIDs")
    for item in components:
        links = {"simulation_parent_uid": item.get("simulation_parent_uid"),
                 "target_uid": (item.get("attachment") or {}).get("target_uid")}
        for field, value in links.items():
            if value is not None and (value not in ids or value == item["uid"]):
                raise ValueError(f"Native object {item['uid']} has invalid {field} {value}")


def validate_mask(project):
    """Allow editor provenance on imported masks while checking native IDs and links."""
    check_numbers(project)
    validate_project({k: v for k, v in project.items() if k not in ("description", "packing")})


def project_payload(spec, design, components, settings=None):
    """Add editor-only metadata after building and checking the export."""
    components = deepcopy(components)
    next_group = 1
    if settings is not None:
        parent = next(c for c in components if c["uid"] == design.target_uid)
        key = "lumerical_rf_export_settings" if design.simulation["domain"] == "rf" else "lumerical_export_settings"
        parent[key] = dict(deepcopy(settings), run_after_build=False)
        parent["requested_reports"] = list(design.reports)
        parent["requested_propagation_direction"] = design.simulation.get("propagation_direction")
        for c in components:
            c["group_id"] = "G1"
        next_group += 1
    for item, component in zip(spec["components"], components):
        component["source_spec_version"] = spec["spec_version"]
        if "id" in item:
            component["spec_id"] = item["id"]
    layers = dict(LAYER_NAME_MAP)
    layers.update(edge_coupler_layer_name_map(edge_coupler_total_count(components)))
    project = dict(format="photonic-layout-native", version=1, components=components,
                   next_uid=max(c["uid"] for c in components) + 1, next_group_id=next_group,
                   next_array_id=1, next_module_instance_id=1, layer_map=layers)
    validate_project(project)
    return project
