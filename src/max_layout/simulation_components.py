"""Component construction and automatic simulation placement shared with the editor."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .constants import LINEAR_SLAB_ETCH_KIND, DEFAULT_COMPONENT_VALUES, EDGE_COUPLER_COMPONENT_KINDS
from .geometry.edge_coupler import assign_edge_coupler_layers
from .geometry.rf_taper import synchronize_rf_taper_points
from .geometry.shapes import mmi_total_length
from .ports import component_global_ports
from .simulation_settings import automatic_port_names, default_stack
from .utils import safe_json_copy


MMI_STACK_PRESET = "TFLN MMI (3 um SiO2)"
MMI_STACK_VERSION = 1
GRATING_AUTO_MESH_VERSION = 1


LINEAR_SLAB_ETCH_STACK_PRESET = "Linear Slab Etch TFLN"


def linear_slab_etch_lumerical_export_settings(
    saved: dict[str, Any] | None,
    component: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = copy.deepcopy(saved or {})
    if not settings:
        stack = default_stack(LINEAR_SLAB_ETCH_STACK_PRESET)
        params = (component or {}).get("params", {})
        slab_thickness = float(params.get("slab_tfln_thickness", 0.2))
        rib_thickness = float(params.get("rib_tfln_thickness", 0.2))
        cross_section = next(row for row in stack if row.get("role") == "geometry")
        cross_section["thickness_um"] = slab_thickness + rib_thickness
        cross_section["etch_depth_um"] = rib_thickness
        settings.update({
            "stack_preset": LINEAR_SLAB_ETCH_STACK_PRESET,
            "material_stack": stack,
            "wavelength_start_um": 1.26,
            "wavelength_stop_um": 1.36,
            "frequency_points": 31,
            "dimension": "3D",
        })
    return settings


def optical_export_settings(settings_component):
    """Resolve device defaults and migrate saved settings before selecting a scope."""
    saved = settings_component.get("lumerical_export_settings", {}) if settings_component else {}
    if settings_component and settings_component.get("kind") == "1x2 MMI":
        saved = mmi_lumerical_export_settings(saved)
    if settings_component and settings_component.get("kind") == "Grating coupler":
        saved = grating_lumerical_export_settings(saved)
    if settings_component and settings_component.get("kind") == LINEAR_SLAB_ETCH_KIND:
        saved = linear_slab_etch_lumerical_export_settings(saved, settings_component)
    if settings_component and settings_component.get("kind") == "GC-SOI" and saved:
        saved = copy.deepcopy(saved)
        # Migrate the first compact-domain preset, which cropped the
        # terminal arc and enabled half-width symmetry by default. Keep
        # later user-edited bounds untouched.
        if int(saved.get("gc_domain_version", 0)) < 3:
            saved.pop("domain_padding_um", None)
            saved["official_gc_domain"] = True
            saved["use_y_antisymmetry"] = False
            saved["gc_domain_version"] = 3
    if settings_component and settings_component.get("kind") == "GC-SOI" and not saved:
        saved = {
            "stack_preset": "SOI grating coupler (Ansys)",
            "material_stack": default_stack("SOI grating coupler (Ansys)"),
            "wavelength_start_um": 1.50,
            "wavelength_stop_um": 1.60,
            "frequency_points": 31,
            "resource_mode": "GPU",
            "dimension": "3D",
            "official_gc_domain": True,
            "use_y_antisymmetry": False,
            "gc_domain_version": 3,
        }
    return saved


def _material_stack_signature(stack: list[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    """Comparable stack signature used only for safe default migration."""
    signature = []
    for row in stack:
        role = "geometry" if str(row.get("role", "background")).lower() == "geometry" else "background"
        thickness_um = float(row.get("thickness_um", 0.0))
        raw_layers = row.get("gds_layers", [row.get("gds_layer", 0)])
        if isinstance(raw_layers, (str, int, float)):
            raw_layers = [raw_layers]
        signature.append(
            (
                str(row.get("name", "")),
                str(row.get("material", "")),
                thickness_um,
                float(row.get("etch_depth_um", thickness_um if role == "geometry" else 0.0)),
                float(row.get("sidewall_angle_deg", 90.0)),
                role,
                tuple(int(value) for value in raw_layers),
                tuple(int(value) for value in row.get("slab_gds_layers", [])),
                "geometry" if str(row.get("slab_extent", "full")).lower() == "geometry" else "full",
                float(row.get("mesh_factor", 0.2)),
                int(row.get("mesh_order", 3 if bool(row.get("conformal", False)) else 2)),
                bool(row.get("conformal", False)),
            )
        )
    return tuple(signature)


def mmi_lumerical_export_settings(saved: dict[str, Any] | None) -> dict[str, Any]:
    """Use the oxide-only MMI stack unless the user already customized it."""
    settings = copy.deepcopy(saved or {})
    saved_stack = settings.get("material_stack")
    legacy_default = (
        int(settings.get("mmi_stack_version", 0)) < MMI_STACK_VERSION
        and str(settings.get("stack_preset", "TFLN on SiO2")) == "TFLN on SiO2"
        and (
            not saved_stack
            or _material_stack_signature(list(saved_stack))
            == _material_stack_signature(default_stack("TFLN on SiO2"))
        )
    )
    if not settings or legacy_default:
        settings["stack_preset"] = MMI_STACK_PRESET
        settings["material_stack"] = default_stack(MMI_STACK_PRESET)
    settings["mmi_stack_version"] = MMI_STACK_VERSION
    return settings


def grating_lumerical_export_settings(saved: dict[str, Any] | None) -> dict[str, Any]:
    """Default a TFLN grating coupler to Lumerical's automatic mesh.

    A zero per-layer mesh factor means that no layer mesh-override object is
    created, leaving the 3D FDTD mesh accuracy setting in control.  Migrate
    only the former untouched TFLN preset so user-edited stacks remain intact.
    """
    settings = copy.deepcopy(saved or {})
    saved_stack = settings.get("material_stack")
    legacy_default = (
        int(settings.get("grating_auto_mesh_version", 0)) < GRATING_AUTO_MESH_VERSION
        and str(settings.get("stack_preset", "TFLN on SiO2")) == "TFLN on SiO2"
        and (
            not saved_stack
            or _material_stack_signature(list(saved_stack))
            == _material_stack_signature(default_stack("TFLN on SiO2"))
        )
    )
    if not settings or legacy_default:
        automatic_stack = default_stack("TFLN on SiO2")
        for row in automatic_stack:
            row["mesh_factor"] = 0.0
        settings["stack_preset"] = "TFLN on SiO2"
        settings["material_stack"] = automatic_stack
    settings["grating_auto_mesh_version"] = GRATING_AUTO_MESH_VERSION
    return settings


def automatic_waveguide_port_span_um(
    component: dict[str, Any], port_name: str = ""
) -> float:
    """Platform-aware transverse span for automatically placed waveguide planes.

    The current general photonic library is TFLN-first, so its automatic
    planes are at least 3 um and at least twice the endpoint waveguide width.
    GC-SOI remains tied to the separate official-example span.
    """
    kind = str(component.get("kind", ""))
    params = component.get("params", {})
    if kind == "GC-SOI":
        return max(0.5, float(params.get("waveguide_monitor_span_um", 2.5)))
    if kind == "Taper":
        width_um = float(
            params.get("width_start", 1.2)
            if str(port_name) == "left"
            else params.get("width_end", params.get("width_start", 1.2))
        )
    elif kind in EDGE_COUPLER_COMPONENT_KINDS:
        width_um = float(
            params.get("top_tip_width", 0.2)
            if str(port_name) == "tip"
            else params.get("top_end_width", 1.2)
        )
    elif kind in {"Grating coupler", "1x2 MMI", "Cascaded MMI", "MMI + Reference"}:
        width_um = float(params.get("wg_width", params.get("width", 1.2)))
    else:
        width_um = float(params.get("width", params.get("wg_width", 1.2)))
    requested_um = float(
        params.get(
            "waveguide_monitor_span_um",
            params.get("waveguide_port_span_um", 0.0),
        )
    )
    return max(3.0, 2.0 * abs(width_um), requested_um)


def _standard_grating_focus_offset_um(params: dict[str, Any]) -> float:
    """Centerline shift between nominal taper length and its actual focus."""
    aperture_deg = float(params.get("alpha_t", 25.0))
    half_angle_rad = 0.5 * math.radians(aperture_deg)
    tangent = math.tan(half_angle_rad)
    if not 0.0 < aperture_deg < 180.0 or abs(tangent) < 1e-15:
        raise ValueError("Grating aperture angle must be between 0 and 180 degrees")
    return 0.5 * float(params.get("wg_width", 1.2)) / tangent


def migrate_grating_fiber_offset_parameter(component: dict[str, Any]) -> bool:
    """Normalize legacy grating alignment names to canonical parent keys.

    The old standard-GC reference omitted the focusing taper's focal shift.
    Its value is converted so an existing layout keeps the same physical fiber
    center.  The canonical value is always a signed micrometre distance along
    local X and never introduces a local-Y displacement.  ``angle_theta`` is
    likewise the single parent value shared by the fiber structure, source
    port, and passive power plane; old SOI projects used ``fiber_tilt_deg``.
    """
    kind = str(component.get("kind", ""))
    if kind not in {"Grating coupler", "GC-SOI"}:
        return False
    params = component.setdefault("params", {})
    changed = False
    legacy_keys = (
        (
            "fiber_x_from_grating_start_um",
            "fiber_offset_after_taper_um",
            "fiber_offset_from_flare_um",
        )
        if kind == "GC-SOI"
        else (
            "fiber_offset_after_taper_um",
            "fiber_offset_from_flare_um",
            "fiber_x_from_grating_start_um",
        )
    )
    if "fiber_offset" not in params:
        default_value = 2.74533 if kind == "GC-SOI" else 5.0
        legacy_value = next(
            (params[key] for key in legacy_keys if key in params),
            None,
        )
        if legacy_value is None:
            params["fiber_offset"] = default_value
        elif kind == "GC-SOI":
            params["fiber_offset"] = float(legacy_value)
        else:
            # Old x = wg_length + taper_L + legacy.  New x uses the
            # geometry-exact flare boundary, so add the omitted focal shift.
            params["fiber_offset"] = (
                float(legacy_value) + _standard_grating_focus_offset_um(params)
            )
        changed = True
    for key in legacy_keys:
        if key in params:
            params.pop(key, None)
            changed = True
    if "angle_theta" not in params:
        legacy_theta = params.get("fiber_tilt_deg")
        params["angle_theta"] = float(
            legacy_theta if legacy_theta is not None
            else (10.0 if kind == "GC-SOI" else 7.0)
        )
        changed = True
    if "fiber_tilt_deg" in params:
        params.pop("fiber_tilt_deg", None)
        changed = True
    gaussian_defaults: dict[str, Any] = {
        "excitation_type": "fiber_mode",
        "gaussian_waist_radius_um": 4.5,
        "gaussian_distance_from_waist_um": 0.0,
        "gaussian_source_span_um": 20.0,
        "gaussian_multifrequency_points": 5,
        "gaussian_source_depth_in_cladding_um": 0.1,
        "gaussian_input_monitor_span_scale": 1.2,
    }
    for key, default in gaussian_defaults.items():
        if key not in params:
            params[key] = default
            changed = True
    raw_excitation = str(params.get("excitation_type", "fiber_mode")).strip().lower()
    normalized_excitation = (
        "gaussian_beam"
        if raw_excitation.replace("-", "_").replace(" ", "_")
        in {"gaussian", "gaussian_beam", "gaussian_source", "gaussian_port"}
        else "fiber_mode"
    )
    if params.get("excitation_type") != normalized_excitation:
        params["excitation_type"] = normalized_excitation
        changed = True
    return changed


def grating_excitation_type(component: dict[str, Any]) -> str:
    """Return the canonical grating source choice stored in project JSON."""
    migrate_grating_fiber_offset_parameter(component)
    return str(component.get("params", {}).get("excitation_type", "fiber_mode"))


def grating_angle_theta_deg(component: dict[str, Any]) -> float:
    """Return the one parent-controlled fiber/source tilt in degrees."""
    kind = str(component.get("kind", ""))
    if kind not in {"Grating coupler", "GC-SOI"}:
        raise ValueError("angle_theta is defined only for grating couplers")
    # This migration writes the editable UI default or a legacy fiber_tilt_deg
    # into the parent JSON once.  Every companion reads that one stored value.
    migrate_grating_fiber_offset_parameter(component)
    params = component.get("params", {})
    if "angle_theta" not in params:
        raise ValueError("Grating parent JSON is missing its authoritative angle_theta")
    value = float(params["angle_theta"])
    if not math.isfinite(value) or value < 0.0 or value >= 90.0:
        raise ValueError("Grating fiber angle_theta must be at least 0 and below 90 degrees")
    return value


def grating_first_flare_local_x_um(component: dict[str, Any]) -> float:
    """Nominal first-flare plane in the grating component's local X frame."""
    kind = str(component.get("kind", ""))
    params = component.get("params", {})
    if kind == "GC-SOI":
        return float(params.get("wg_length", 10.0)) + float(params.get("radius", 25.0))
    if kind == "Grating coupler":
        return (
            float(params.get("wg_length", 5.0))
            - _standard_grating_focus_offset_um(params)
            + float(params.get("taper_L", 22.0))
        )
    raise ValueError("Fiber offset is defined only for grating couplers")


def grating_fiber_center_local_um(component: dict[str, Any]) -> tuple[float, float]:
    """Fiber bottom center: first flare plus ``fiber_offset`` on local X only."""
    params = component.get("params", {})
    if "fiber_offset" in params:
        offset_um = float(params["fiber_offset"])
    else:
        kind = str(component.get("kind", ""))
        legacy_keys = (
            ("fiber_x_from_grating_start_um", "fiber_offset_after_taper_um", "fiber_offset_from_flare_um")
            if kind == "GC-SOI"
            else ("fiber_offset_after_taper_um", "fiber_offset_from_flare_um", "fiber_x_from_grating_start_um")
        )
        offset_um = float(next(
            (params[key] for key in legacy_keys if key in params),
            2.74533 if kind == "GC-SOI" else 5.0,
        ))
        if kind == "Grating coupler" and any(key in params for key in legacy_keys):
            offset_um += _standard_grating_focus_offset_um(params)
    return grating_first_flare_local_x_um(component) + offset_um, 0.0


def _automatic_grating_excitation_companions(
    window: Any,
    component: dict[str, Any],
    source_port_order: int,
) -> list[dict[str, Any]]:
    """Build one exclusive grating source family and its input-power plane.

    ``fiber_mode`` retains the established fiber geometry plus eigenmode FDTD
    port. ``gaussian_beam`` replaces both with one native Gaussian source.
    The passive Z-normal power monitor is shared by both choices so coupling
    efficiencies always use measured incident power rather than an assumed
    unit source amplitude.
    """
    if str(component.get("kind", "")) not in {"Grating coupler", "GC-SOI"}:
        return []
    migrate_grating_fiber_offset_parameter(component)
    params = component.get("params", {})
    is_soi = str(component.get("kind", "")) == "GC-SOI"
    excitation_type = grating_excitation_type(component)
    local_x, local_y = grating_fiber_center_local_um(component)
    offset_um = float(params["fiber_offset"])
    theta_deg = grating_angle_theta_deg(component)
    orientation_deg = float(component.get("orientation_deg", 0.0))
    orientation_rad = math.radians(orientation_deg)
    source_x = (
        float(component.get("x", 0.0))
        + local_x * math.cos(orientation_rad)
        - local_y * math.sin(orientation_rad)
    )
    source_y = (
        float(component.get("y", 0.0))
        + local_x * math.sin(orientation_rad)
        + local_y * math.cos(orientation_rad)
    )
    source_distance_um = 0.0
    source_z_reference = "top of stack"
    if is_soi:
        tox_offset_um = float(params.get("fiber_tox_offset_um", 0.65))
        source_distance_um = (
            tox_offset_um * math.cos(math.radians(theta_deg)) - 0.35
        )
        source_z_reference = "top of SiO2 cladding"
    if excitation_type == "gaussian_beam":
        source_z_reference = "top of SiO2 cladding"
        source_distance_um = -max(
            0.0,
            float(params.get("gaussian_source_depth_in_cladding_um", 0.1)),
        )

    built: list[dict[str, Any]] = []
    if excitation_type == "fiber_mode":
        fiber = window.make_component("Fiber geometry", source_x, source_y)
        fiber["orientation_deg"] = orientation_deg
        fiber["auto_placed"] = True
        fiber["simulation_parent_uid"] = int(component["uid"])
        fiber["fiber_offset_um"] = offset_um
        fiber["params"].update(
            {
                "name": f"uid_{int(component['uid'])}_fiber",
                "angle theta": theta_deg,
                "angle phi": 0.0,
                "distance_um": 0.0,
                "z reference": (
                    "center of SiO2 cladding" if is_soi
                    else "top of SiO2 cladding"
                ),
                "core diameter_um": float(params.get("fiber_core_diameter_um", 9.0)),
                "core index": float(params.get("fiber_core_index", 1.44427)),
                "cladding diameter_um": float(params.get("fiber_cladding_diameter_um", 50.0)),
                "cladding index": float(params.get("fiber_cladding_index", 1.43482)),
                "fiber length_um": float(params.get("fiber_length_um", 20.0)),
            }
        )
        built.append(fiber)

        source = window.make_component("Fiber-axis FDTD port", source_x, source_y)
        source["orientation_deg"] = orientation_deg
        source["auto_placed"] = True
        source["simulation_parent_uid"] = int(component["uid"])
        source["fiber_offset_um"] = offset_um
        source["params"].update(
            {
                "name": f"uid_{int(component['uid'])}_fiber_axis",
                "order": int(source_port_order),
                "dir": "Backward",
                "fiber plane role": "source",
                "angle theta": theta_deg,
                "angle phi": 0.0,
                "align to fiber axis": True,
                "rotation offset_um": 4.0
                * float(params.get("fiber_core_diameter_um", 9.0))
                * math.tan(math.radians(theta_deg)),
                "distance_um": source_distance_um,
                "z reference": source_z_reference,
            }
        )
        source_span_um = float(source["params"].get("span_um", 20.0))
    else:
        source = window.make_component("Gaussian source", source_x, source_y)
        source["orientation_deg"] = orientation_deg
        source["auto_placed"] = True
        source["simulation_parent_uid"] = int(component["uid"])
        source["simulation_parent_port"] = "gaussian_source"
        source["fiber_offset_um"] = offset_um
        source["params"].update(
            {
                "name": f"uid_{int(component['uid'])}_gaussian_source",
                "injection axis": "Z",
                "direction": "Backward",
                "angle theta": theta_deg,
                "angle phi": 0.0,
                "polarization": "local TE",
                "polarization angle": 90.0,
                "waist radius_um": max(
                    0.001, float(params.get("gaussian_waist_radius_um", 4.5))
                ),
                "distance from waist_um": float(
                    params.get("gaussian_distance_from_waist_um", 0.0)
                ),
                "span_um": max(
                    0.001, float(params.get("gaussian_source_span_um", 20.0))
                ),
                "amplitude": 1.0,
                "multifrequency beam calculation": True,
                "frequency points": max(
                    1, int(params.get("gaussian_multifrequency_points", 5))
                ),
                "input monitor span scale": max(
                    1.0,
                    float(params.get("gaussian_input_monitor_span_scale", 1.2)),
                ),
                # Shared placement fields keep the preview and exporter on
                # the same stack-relative source plane as the fiber option.
                "z reference": source_z_reference,
                "distance_um": source_distance_um,
            }
        )
        source_span_um = float(source["params"]["span_um"])
    built.append(source)

    below_source_um = max(
        0.001, float(params.get("fiber_power_monitor_below_source_um", 0.1))
    )
    source_phi_rad = orientation_rad + math.radians(
        float(source["params"].get("angle phi", 0.0))
    )
    lateral_um = below_source_um * math.tan(math.radians(theta_deg))
    monitor_span_scale = (
        max(1.0, float(params.get("gaussian_input_monitor_span_scale", 1.2)))
        if excitation_type == "gaussian_beam"
        else 1.0
    )
    projected_span_um = monitor_span_scale * source_span_um / max(
        math.cos(math.radians(theta_deg)), 1e-3
    )
    input_power = window.make_component(
        "Power monitor",
        source_x - lateral_um * math.cos(source_phi_rad),
        source_y - lateral_um * math.sin(source_phi_rad),
    )
    input_power["orientation_deg"] = orientation_deg
    input_power["auto_placed"] = True
    input_power["simulation_parent_uid"] = int(component["uid"])
    input_power["simulation_parent_port"] = "fiber_input_power"
    input_power["fiber_offset_um"] = offset_um
    input_power["params"].update(
        {
            "name": f"uid_{int(component['uid'])}_fiber_input_power",
            "fiber plane role": "input power measurement",
            "monitor geometry": "surface",
            "plane normal": "Z",
            "z reference": source_z_reference,
            "distance_um": source_distance_um - below_source_um,
            "x span": projected_span_um,
            "y span": projected_span_um,
            "z span": 0.0,
            # Alignment metadata follows the source axis while the actual DFT
            # monitor remains an ordinary horizontal Z-normal plane.
            "angle theta": theta_deg,
            "angle phi": float(source["params"].get("angle phi", 0.0)),
            "align to fiber axis": True,
            "expected propagation sign": -1.0,
        }
    )
    built.append(input_power)
    return built


class ComponentFactory:
    def __init__(self):
        self.components = []
        self.next_uid = 1

    def make_component(self, kind: str, x: float, y: float) -> dict[str, Any]:
        params = safe_json_copy(DEFAULT_COMPONENT_VALUES[kind])
        if kind in {"FDTD port", "Fiber-axis FDTD port"}:
            order = 1 + sum(
                component.get("kind") in {"FDTD port", "Fiber-axis FDTD port"}
                for component in self.components
            )
            params["name"] = f"opt_{order}"
            params["order"] = order
        elif kind == "Gaussian source":
            count = 1 + sum(
                component.get("kind") == "Gaussian source"
                for component in self.components
            )
            params["name"] = f"gaussian_source_{count}"
        elif kind in {"Power monitor", "Mode expansion monitor", "Field profile monitor"}:
            prefix = {
                "Power monitor": "power_monitor",
                "Mode expansion monitor": "mode_expansion",
                "Field profile monitor": "field_profile",
            }[kind]
            count = 1 + sum(component.get("kind") == kind for component in self.components)
            params["name"] = f"{prefix}_{count}"
        elif kind == "RF mode port":
            used_orders = {
                int(component.get("params", {}).get("order", 0))
                for component in self.components
                if component.get("kind") == "RF mode port"
            }
            order = 1
            while order in used_orders:
                order += 1
            params["name"] = f"rf_port_{order}"
            params["order"] = order
        elif kind == "RF power monitor":
            used_names = {
                str(component.get("params", {}).get("name", ""))
                for component in self.components
                if component.get("kind") == "RF power monitor"
            }
            count = 1
            while f"rf_power_{count}" in used_names:
                count += 1
            params["name"] = f"rf_power_{count}"
        component = {
            "uid": self.next_uid,
            "kind": kind,
            "x": float(x),
            "y": float(y),
            "orientation_deg": 0.0,
            "mirrored": False,
            "params": params,
            "attachment": None,
        }
        if kind in EDGE_COUPLER_COMPONENT_KINDS:
            assign_edge_coupler_layers([*self.components, component])
        synchronize_rf_taper_points(component)
        self.next_uid += 1
        return component

    def automatic_simulation_companions(self, component: dict[str, Any]) -> list[dict[str, Any]]:
        """Create movable Ansys-style ports for common optical components.

        The planes sit at the physical optical endpoints. The export dialog's
        2 µm default domain clearance and the notebook's boundary-extension
        geometry continue each ported waveguide through the corresponding PML.
        """
        kind = str(component.get("kind", ""))
        component_params = component.get("params", {})
        mmi_neff_tolerance = max(
            0.0, float(component_params.get("waveguide_neff_tolerance", 0.3))
        )
        mmi_mode_search_count = max(
            1, int(component_params.get("waveguide_mode_search_count", 20))
        )
        requested_ports = automatic_port_names(component)
        if not requested_ports:
            return []

        global_ports = component_global_ports(component)
        companions: list[dict[str, Any]] = []
        next_order = 1 + sum(
            existing.get("kind") in {"FDTD port", "Fiber-axis FDTD port"}
            for existing in self.components
        )
        automatic_order_base = next_order
        for port_name in requested_ports:
            port = global_ports.get(port_name)
            if not port or str(port.get("domain", "optical")) != "optical":
                continue
            outward = float(port["outward_orientation_deg"]) % 360.0
            center = tuple(map(float, port["center"]))
            port_offset_um = 0.0
            if kind in {"Grating coupler", "GC-SOI"} and port_name == "waveguide_point":
                port_offset_um = max(
                    0.0,
                    float(component.get("params", {}).get(
                        "fdtd_port_offset_from_waveguide_end_um", 2.0
                    )),
                )
                inward_angle = math.radians(outward + 180.0)
                center = (
                    center[0] + port_offset_um * math.cos(inward_angle),
                    center[1] + port_offset_um * math.sin(inward_angle),
                )
            elif kind == "1x2 MMI":
                port_offset_um = max(
                    0.0,
                    float(component.get("params", {}).get("fdtd_port_clearance_um", 2.0)),
                )
                inward_angle = math.radians(outward + 180.0)
                center = (
                    center[0] + port_offset_um * math.cos(inward_angle),
                    center[1] + port_offset_um * math.sin(inward_angle),
                )
            if kind in {"Grating coupler", "GC-SOI"} and port_name == "waveguide_point":
                grating_params = component.get("params", {})
                monitor_span_um = automatic_waveguide_port_span_um(component, port_name)
                before_mode_um = max(
                    0.0,
                    float(grating_params.get("waveguide_total_power_before_mode_um", 1.0)),
                )
                inward_angle = math.radians(outward + 180.0)
                total_center = (
                    center[0] + before_mode_um * math.cos(inward_angle),
                    center[1] + before_mode_um * math.sin(inward_angle),
                )
                power_name = f"uid_{int(component['uid'])}_waveguide_total_power"
                total_power = self.make_component(
                    "Power monitor", float(total_center[0]), float(total_center[1])
                )
                total_power["orientation_deg"] = outward
                total_power["auto_placed"] = True
                total_power["simulation_parent_uid"] = int(component["uid"])
                total_power["simulation_parent_port"] = port_name
                total_power["grating_monitor_role"] = "waveguide_total_power"
                total_power["waveguide_end_offset_um"] = port_offset_um + before_mode_um
                total_power["params"].update(
                    {
                        "name": power_name,
                        "monitor geometry": "surface",
                        "plane normal": "X",
                        "distance_um": 0.0,
                        "x span": 0.0,
                        "y span": monitor_span_um,
                        "z span": 2.25,
                    }
                )
                companions.append(total_power)

            placed = self.make_component("FDTD port", float(center[0]), float(center[1]))
            placed["orientation_deg"] = outward
            placed["auto_placed"] = True
            placed["simulation_parent_uid"] = int(component["uid"])
            placed["simulation_parent_port"] = port_name
            placed["waveguide_end_offset_um"] = port_offset_um
            placed["params"].update(
                {
                    "name": f"uid_{int(component['uid'])}_{port_name}",
                    "order": next_order,
                    "pos": "Right",
                    "plane normal": "X",
                    "distance_um": 0.0,
                    "span_um": automatic_waveguide_port_span_um(component, port_name),
                }
            )
            if kind == "1x2 MMI":
                # The three access waveguides have the same cross-section, so
                # their ports must select the same Ey-dominant fundamental TE
                # family around one platform effective-index target.
                placed["params"].update(
                    {
                        "mode": "fundamental TE mode",
                        "polarization": "local TE",
                        "target neff": 0.0,
                        "target neff strategy": "automatic material-index midpoint",
                        "neff tolerance": mmi_neff_tolerance,
                        "mode search count": mmi_mode_search_count,
                    }
                )
            elif kind in {"Grating coupler", "GC-SOI"} and port_name == "waveguide_point":
                placed["params"].update(
                    {
                        "mode": "fundamental TE mode",
                        "polarization": "local TE",
                        "target neff": 0.0,
                        "target neff strategy": "automatic material-index midpoint",
                        "neff tolerance": max(
                            0.0, float(component_params.get("waveguide_neff_tolerance", 0.3))
                        ),
                        "mode search count": max(
                            1, int(component_params.get("waveguide_mode_search_count", 20))
                        ),
                    }
                )
            next_order += 1
            companions.append(placed)

        if kind == "1x2 MMI":
            input_port = global_ports.get("left_external")
            taper_start = global_ports.get("left_straight_end")
            if input_port and taper_start:
                outward = float(input_port["outward_orientation_deg"]) % 360.0
                input_straight_um = max(0.1, float(component.get("params", {}).get("input_length", 6.0)))
                before_taper_um = min(
                    max(0.1, float(component.get("params", {}).get("input_reference_before_taper_um", 2.0))),
                    max(0.1, input_straight_um - 0.1),
                )
                toward_input_angle = math.radians(outward)
                taper_x, taper_y = map(float, taper_start["center"])
                reference_x = taper_x + before_taper_um * math.cos(toward_input_angle)
                reference_y = taper_y + before_taper_um * math.sin(toward_input_angle)
                reference = self.make_component("Power monitor", reference_x, reference_y)
                reference["orientation_deg"] = outward
                reference["auto_placed"] = True
                reference["simulation_parent_uid"] = int(component["uid"])
                reference["simulation_parent_port"] = "left_external"
                reference["mmi_input_reference_before_taper_um"] = before_taper_um
                reference["params"].update(
                    {
                        "name": f"uid_{int(component['uid'])}_input_reference",
                        "monitor geometry": "surface",
                        "plane normal": "X",
                        "distance_um": 0.0,
                        "x span": 0.0,
                        "y span": automatic_waveguide_port_span_um(
                            component, "left_external"
                        ),
                        "z span": 2.25,
                    }
                )
                companions.append(reference)

            # A Z-normal longitudinal profile through the device center shows
            # how the launched fundamental mode expands and interferes along
            # the input taper, MMI body, and output tapers.
            total_length_um = mmi_total_length(component.get("params", {}))
            local_center = np.asarray([0.5 * total_length_um, 0.0], dtype=float)
            device_angle = float(component.get("orientation_deg", 0.0))
            world_center = np.asarray(
                [float(component.get("x", 0.0)), float(component.get("y", 0.0))],
                dtype=float,
            ) + np.asarray(
                [
                    local_center[0] * math.cos(math.radians(device_angle)),
                    local_center[0] * math.sin(math.radians(device_angle)),
                ]
            )
            profile = self.make_component("Field profile monitor", float(world_center[0]), float(world_center[1]))
            profile["orientation_deg"] = device_angle
            profile["auto_placed"] = True
            profile["simulation_parent_uid"] = int(component["uid"])
            profile["simulation_parent_port"] = "mmi_longitudinal_field"
            profile["params"].update(
                {
                    "name": f"uid_{int(component['uid'])}_mmi_field",
                    "monitor geometry": "surface",
                    "plane normal": "Z",
                    "z reference": "device center",
                    "distance_um": 0.0,
                    "x span": total_length_um,
                    "y span": max(float(component.get("params", {}).get("mmi_width", 6.0)) + 2.0, float(component.get("params", {}).get("port_sep", 3.25)) + 4.0),
                    "z span": 0.0,
                }
            )
            companions.append(profile)

        if kind in {"Grating coupler", "GC-SOI"}:
            source_family = _automatic_grating_excitation_companions(
                self, component, automatic_order_base
            )
            companions.extend(source_family)
            # A fiber source occupies port order 1.  A Gaussian source is not
            # part of the FDTD port group, so the waveguide receiver is port 1.
            receiver_order = (
                automatic_order_base + 1
                if grating_excitation_type(component) == "fiber_mode"
                else automatic_order_base
            )
            for companion in companions:
                if (
                    companion.get("kind") == "FDTD port"
                    and companion.get("simulation_parent_port") == "waveguide_point"
                ):
                    companion.setdefault("params", {}).update(
                        {
                            "order": receiver_order,
                            "mode": "fundamental TE mode",
                            "span_um": automatic_waveguide_port_span_um(
                                component, "waveguide_point"
                            ),
                        }
                    )
        return companions
