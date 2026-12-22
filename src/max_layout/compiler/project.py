"""Render a validated engineering spec in the editor's native project format."""
from __future__ import annotations

from ..constants import LAYER_NAME_MAP, edge_coupler_layer_name_map, edge_coupler_total_count


def project_payload(spec, design, components, settings=None):
    """Add editor-only metadata after building and checking the export."""
    next_group = 1
    if settings is not None:
        parent = components[0]
        parent["lumerical_export_settings"] = dict(settings, run_after_build=False)
        parent["requested_reports"] = design.reports
        parent["requested_propagation_direction"] = design.simulation.get("propagation_direction")
        for c in components:
            c["group_id"] = "G1"
        next_group += 1
    for item, component in zip(spec["components"], design.components):
        component["source_spec_version"] = spec["spec_version"]
        if "id" in item:
            component["spec_id"] = item["id"]
    layers = dict(LAYER_NAME_MAP)
    layers.update(edge_coupler_layer_name_map(edge_coupler_total_count(components)))
    return dict(format="photonic-layout-native", version=1, components=components,
                next_uid=max(c["uid"] for c in components) + 1, next_group_id=next_group,
                next_array_id=1, next_module_instance_id=1, layer_map=layers)
