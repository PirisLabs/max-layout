"""Qt-free definitions shared by the export dialogs, exporter and schema tools."""
from __future__ import annotations

from copy import deepcopy
import math
import re
from typing import Any, Iterable

from .constants import COMPONENT_SPECS, LINEAR_SLAB_ETCH_KIND

AUTOMATIC_PORTS = {
    "Straight": ["left", "right"],
    "Taper": ["left", "right"],
    "S-bend": ["left", "right"],
    "Euler bend": ["start", "end"],
    "1x2 MMI": ["left_external", "upper_right", "lower_right"],
    "Cascaded MMI": ["input"],  # leaf ports depend on N_levels
    "MMI + Reference": ["left_external", "upper_right", "lower_right", "reference_left_external", "reference_right"],
    "MZI + CPW modulator": ["optical_left", "optical_right"],
    "MZI + segmented-electrode modulator": ["optical_left", "optical_right"],
    "Grating coupler": ["waveguide_point"],
    "GC-SOI": ["waveguide_point"],
    LINEAR_SLAB_ETCH_KIND: ["input_fiber", "waveguide_point"],
}


def automatic_port_names(component):
    names = AUTOMATIC_PORTS.get(component["kind"], [])
    if component["kind"] == "Cascaded MMI":
        params = component["params"]
        levels = int(params.get("N_levels", params.get("N_mmi", 1)))
        if not 1 <= levels <= 8:
            raise ValueError("Cascaded MMI requires 1 to 8 levels")
        return [*names, *(f"leaf_{i}" for i in range(1, 2**levels + 1))]
    return names


LIMITS = {'auto_shutoff_min': [1e-12, 1.0],
 'dt_stability_factor': [0.1, 0.99],
 'etch_depth_um': [0.0, 1000000.0],
 'frequency_points': [3, 10001],
 'mesh_accuracy': [1, 8],
 'mesh_factor': [0.0, 1000.0],
 'mesh_order': [1, 1000],
 'sidewall_angle_deg': [0.001, 179.999],
 'simulation_time_fs': [1, 1000000000.0],
 'tfln_temperature_K': [1.0, 2000.0],
 'thickness_um': [0.0, 1000000.0],
 'wavelength_start_um': [0.01, 1000],
 'wavelength_stop_um': [0.01, 1000]}
OPTIONS = {'pml_profile': ['Standard', 'Stabilized'], 'tfln_crystal_cut': ['X', 'Y', 'Z']}
DEFAULTS = {'auto_shutoff_min': 1e-06,
 'dt_stability_factor': 0.99,
 'frequency_points': 31,
 'mesh_accuracy': 2,
 'pml_profile': 'Standard',
 'simulation_time_fs': 10000.0,
 'tfln_crystal_cut': 'X',
 'tfln_temperature_K': 296.3,
 'wavelength_start_um': 1.25,
 'wavelength_stop_um': 1.35}

MATERIAL_CHOICES = (
    "Air",
    "Si (Silicon) - Palik",
    "SiO2 (Glass) - Palik",
    "LiNbO3",
    "Al2O3",
    "Au (Gold) - CRC",
    "Al (Aluminium) - Palik",
    "Ag (Silver) - Palik",
)


LUMERICAL_SWEEP_MAX_RUNS = 300
LUMERICAL_SWEEP_WARNING_RUNS = 25

_SWEEP_PARAMETER_LABELS = {
    "pitch": "Pitch",
    "duty_cycle": "Filling factor",
    "fill_factor": "Filling factor",
    "N": "Number of grating periods",
    "wg_width": "Waveguide width",
    "width": "Width",
    "length": "Length",
    "radius": "Radius",
    "taper_L": "Taper length",
    "mmi_length": "MMI length",
    "mmi_width": "MMI width",
    "fiber_offset": "Fiber offset",
    "angle_theta": "Angle theta",
    "gap": "Gap",
}

_SWEEP_PARAMETER_CODES = {
    "pitch": "P",
    "duty_cycle": "F",
    "fill_factor": "F",
    "N": "N",
    "fiber_offset": "FO",
    "angle_theta": "TH",
}


def sweep_parameter_label(parameter: str) -> str:
    """Return a concise user-facing name while preserving the JSON key separately."""
    key = str(parameter)
    return _SWEEP_PARAMETER_LABELS.get(key, key.replace("_", " ").strip().title())


def sweep_parameter_code(parameter: str) -> str:
    """Short, filesystem-safe code used in per-point result names."""
    key = str(parameter)
    if key in _SWEEP_PARAMETER_CODES:
        return _SWEEP_PARAMETER_CODES[key]
    words = [word for word in re.split(r"[^A-Za-z0-9]+", key) if word]
    code = "".join(word[0].upper() for word in words) if len(words) > 1 else (words[0][:3].upper() if words else "X")
    return code or "X"


def sweepable_component_parameters(component: dict[str, Any]) -> list[dict[str, Any]]:
    """List scalar geometry parameters suitable for the fast Layer Builder sweep."""
    kind = str(component.get("kind", ""))
    params = component.get("params", {})
    apodized_fill_keys: set[str] = set()
    if str(params.get("fill_factors", "") or "").strip():
        apodized_fill_keys.update({"fill_factor", "duty_cycle"})
    if str(params.get("gc_fill_factors", "") or "").strip():
        apodized_fill_keys.add("gc_fill_factor")
    specs = COMPONENT_SPECS.get(kind, {})
    exact_exclusions = {
        "layer", "datatype", "tolerance", "h_total", "etch_depth",
        "waveguide_effective_index", "waveguide_neff_tolerance",
        "waveguide_mode_search_count", "waveguide_monitor_span_um",
        "waveguide_total_power_before_mode_um", "fdtd_port_offset_from_waveguide_end_um",
        "fdtd_port_clearance_um", "input_reference_before_taper_um",
    }
    excluded_fragments = (
        "wavelength", "mesh", "monitor", "port_", "fiber_", "datatype",
        "tolerance", "layer", "points", "resolution", "order", "label",
    )
    result: list[dict[str, Any]] = []
    for key, value in params.items():
        spec = specs.get(key, [])
        value_type = str(spec[0]) if spec else (
            "int" if isinstance(value, int) and not isinstance(value, bool)
            else "float" if isinstance(value, float) else ""
        )
        lower = str(key).lower()
        if value_type not in {"float", "int"} or type(value) not in (float, int):
            continue
        if str(key) in apodized_fill_keys:
            # The tooth-by-tooth array is the geometry authority. Offering a
            # scalar fill axis here would imply that changing it changes the
            # grating, while the array would actually continue to win.
            continue
        if key in exact_exclusions or lower in exact_exclusions:
            continue
        if lower.endswith(("_layer", "_datatype", "_points", "_tolerance")):
            continue
        # ``port_sep`` is physical MMI branch spacing, not a simulation-port
        # placement control.  Keep it sweepable while excluding the actual
        # port/monitor settings covered by the broad fragment rules.
        if lower not in {"port_sep", "fiber_offset"} and any(
            fragment in lower for fragment in excluded_fragments
        ):
            continue
        numeric = float(value)
        if not math.isfinite(numeric):
            continue
        result.append(
            {
                "parameter": str(key),
                "label": sweep_parameter_label(str(key)),
                "short_name": sweep_parameter_code(str(key)),
                "value_type": value_type,
                "nominal": int(value) if value_type == "int" else numeric,
            }
        )
    priority = {
        "pitch": 0, "duty_cycle": 1, "fill_factor": 1, "N": 2,
        "angle_theta": 3, "fiber_offset": 4,
        "mmi_length": 5, "mmi_width": 6, "taper_L": 7,
        "wg_width": 8, "width": 9, "length": 10, "radius": 11, "gap": 12,
    }
    return sorted(result, key=lambda item: (priority.get(item["parameter"], 100), item["label"]))


MIN_GRATING_FEATURE_UM = 0.1


def check_grating_features(component, axes=()):
    """Bound both tooth and trench, over the Cartesian product of any axes."""
    from .utils import parse_sequence
    params = component["params"]
    kind = component["kind"]
    if kind in {"Grating coupler", "GC-SOI"}:
        prefix = ""
    elif params.get("add_grating_couplers") and "gc_pitch" in params:
        prefix = "gc_"
    else:
        return
    choices = {axis["parameter"]: axis["values"] for axis in axes}
    def values(key):
        return choices.get(key, [params[key]])
    pitch = min(values(prefix + "pitch"))
    expression = str(params.get(prefix + "fill_factors") or "").strip()
    fills = values("duty_cycle" if kind == "GC-SOI" else prefix + "fill_factor")
    if expression:
        fills = []
        counts = (set(math.ceil(params["target_length"]/x) for x in values("pitch") if x > 0)
                  if kind == "GC-SOI" else set(values(prefix + "N")))
        for count in counts:
            if not 1 <= count <= 10000:
                raise ValueError("Grating tooth count outside supported range")
            fills.extend(parse_sequence(expression, int(count)))
    if not fills or any(not math.isfinite(f) or pitch*min(f, 1-f) < MIN_GRATING_FEATURE_UM-1e-12
                        for f in fills):
        raise ValueError(f"Grating minimum feature is {MIN_GRATING_FEATURE_UM*1000:g} nm "
                         "for both teeth and gaps. Adjust pitch or fill factor.")


def normalize_lumerical_sweep_spec(
    component: dict[str, Any],
    axes: Iterable[dict[str, Any]],
    *,
    max_runs: int = LUMERICAL_SWEEP_MAX_RUNS,
) -> dict[str, Any]:
    """Validate and canonicalize explicit Cartesian sweep axes."""
    eligible = {item["parameter"]: item for item in sweepable_component_parameters(component)}
    normalized_axes: list[dict[str, Any]] = []
    seen: set[str] = set()
    point_count = 1
    for raw_axis in axes:
        parameter = str(raw_axis.get("parameter", "")).strip()
        if parameter not in eligible:
            raise ValueError(f"{parameter or 'Selected parameter'} is not available for a fast Lumerical geometry sweep.")
        if parameter in seen:
            raise ValueError(f"Sweep parameter {parameter!r} was selected more than once.")
        seen.add(parameter)
        metadata = eligible[parameter]
        raw_values = list(raw_axis.get("values", []))
        if len(raw_values) < 2:
            raise ValueError(f"{metadata['label']} needs at least two sweep values.")
        values: list[int | float] = []
        for raw_value in raw_values:
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f"{metadata['label']} contains a non-finite sweep value.")
            if parameter == "angle_theta" and not (0.0 <= value < 90.0):
                raise ValueError("Angle theta sweep values must be at least 0 and below 90 degrees.")
            if metadata["value_type"] == "int":
                if not value.is_integer():
                    raise ValueError(f"{metadata['label']} is an integer parameter; every value must be a whole number.")
                values.append(int(value))
            else:
                values.append(value)
        if len({float(value) for value in values}) != len(values):
            raise ValueError(f"{metadata['label']} contains duplicate values, which would waste GPU runs.")
        point_count *= len(values)
        if point_count > int(max_runs):
            raise ValueError(
                f"This Cartesian sweep contains {point_count} runs; the limit is {int(max_runs)}. "
                "Reduce the number of values or parameters."
            )
        normalized_axes.append({**metadata, "values": values})
    if not normalized_axes:
        raise ValueError("Select at least one parameter to sweep.")
    check_grating_features(component, normalized_axes)
    return {
        "version": 1,
        "component_uid": int(component.get("uid", 0)),
        "component_kind": str(component.get("kind", "")),
        "combination_mode": "cartesian",
        "axes": normalized_axes,
        "point_count": point_count,
        "save_each_fsp": False,
    }


STACK_PRESETS: dict[str, list[dict[str, Any]]] = {
    "Linear Slab Etch TFLN": [
        {"name": "Si substrate", "material": "Si (Silicon) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "SiO2 BOX", "material": "SiO2 (Glass) - Palik", "thickness_um": 12.0, "role": "background", "gds_layer": 0},
        {"name": "Exported TFLN cross-section", "material": "LiNbO3", "thickness_um": 0.4, "etch_depth_um": 0.2, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [1], "slab_gds_layers": [8], "slab_extent": "geometry"},
        {"name": "SiO2 cladding", "material": "SiO2 (Glass) - Palik", "thickness_um": 5.0, "role": "background", "gds_layer": 0, "conformal": True},
        {"name": "Top air", "material": "Air", "thickness_um": 1.0, "role": "background", "gds_layer": 0},
    ],
    "TFLN on SiO2": [
        {"name": "Si substrate", "material": "Si (Silicon) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "SiO2 BOX", "material": "SiO2 (Glass) - Palik", "thickness_um": 5.0, "role": "background", "gds_layer": 0},
        {"name": "Exported TFLN cross-section", "material": "LiNbO3", "thickness_um": 0.4, "etch_depth_um": 0.2, "sidewall_angle_deg": 79.0, "role": "geometry", "gds_layers": [1, 2]},
        {"name": "SiO2 cladding", "material": "SiO2 (Glass) - Palik", "thickness_um": 1.0, "role": "background", "gds_layer": 0, "conformal": True},
        {"name": "Top air", "material": "Air", "thickness_um": 1.0, "role": "background", "gds_layer": 0},
        {"name": "Al2O3", "material": "Al2O3", "thickness_um": 0.0, "role": "geometry", "gds_layer": 1},
        {"name": "Metal", "material": "Au (Gold) - CRC", "thickness_um": 0.0, "role": "geometry", "gds_layers": [4, 5]},
    ],
    "TFLN MMI (3 um SiO2)": [
        {"name": "Bottom SiO2", "material": "SiO2 (Glass) - Palik", "thickness_um": 3.0, "role": "background", "gds_layer": 0},
        {"name": "Exported TFLN cross-section", "material": "LiNbO3", "thickness_um": 0.4, "etch_depth_um": 0.2, "sidewall_angle_deg": 79.0, "role": "geometry", "gds_layers": [1, 2]},
        {"name": "SiO2 cladding", "material": "SiO2 (Glass) - Palik", "thickness_um": 1.0, "role": "background", "gds_layer": 0, "conformal": True},
        {"name": "Top air", "material": "Air", "thickness_um": 1.0, "role": "background", "gds_layer": 0},
        {"name": "Al2O3", "material": "Al2O3", "thickness_um": 0.0, "role": "geometry", "gds_layer": 1},
        {"name": "Metal", "material": "Au (Gold) - CRC", "thickness_um": 0.0, "role": "geometry", "gds_layers": [4, 5]},
    ],
    "SOI": [
        {"name": "Si substrate", "material": "Si (Silicon) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "SiO2 BOX", "material": "SiO2 (Glass) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "Exported cross-section", "material": "Si (Silicon) - Palik", "thickness_um": 0.22, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [1, 2]},
        {"name": "SiO2 top cladding", "material": "SiO2 (Glass) - Palik", "thickness_um": 1.0, "role": "background", "gds_layer": 0, "conformal": True},
        {"name": "Al2O3", "material": "Al2O3", "thickness_um": 0.0, "role": "geometry", "gds_layer": 1},
        {"name": "Metal", "material": "Al (Aluminium) - Palik", "thickness_um": 0.0, "role": "geometry", "gds_layers": [4, 5]},
    ],
    "SOI grating coupler (Ansys)": [
        # The official Ansys file uses FDTD mesh accuracy 2 without layer
        # mesh-override objects.  A factor of zero means Automatic here.
        {"name": "Si substrate", "material": "Si (Silicon) - Palik", "thickness_um": 3.0, "role": "background", "gds_layer": 0, "mesh_factor": 0.0, "mesh_order": 2},
        {"name": "SiO2 BOX", "material": "SiO2 (Glass) - Palik", "thickness_um": 1.0, "role": "background", "gds_layer": 0, "mesh_factor": 0.0, "mesh_order": 2},
        {"name": "GC-SOI residual slab", "material": "Si (Silicon) - Palik", "thickness_um": 0.12, "etch_depth_um": 0.12, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [1], "slab_extent": "geometry", "mesh_factor": 0.0, "mesh_order": 2},
        {"name": "GC-SOI upper silicon", "material": "Si (Silicon) - Palik", "thickness_um": 0.10, "etch_depth_um": 0.10, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [2], "slab_extent": "geometry", "mesh_factor": 0.0, "mesh_order": 2},
        {"name": "SiO2 TOX", "material": "SiO2 (Glass) - Palik", "thickness_um": 0.7, "role": "background", "gds_layer": 0, "conformal": True, "mesh_factor": 0.0, "mesh_order": 3},
        {"name": "Top air", "material": "Air", "thickness_um": 0.7, "role": "background", "gds_layer": 0, "mesh_factor": 0.0, "mesh_order": 1},
    ],
    "Al2O3 on SiO2": [
        {"name": "Si substrate", "material": "Si (Silicon) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "SiO2", "material": "SiO2 (Glass) - Palik", "thickness_um": 2.0, "role": "background", "gds_layer": 0},
        {"name": "Exported cross-section", "material": "Al2O3", "thickness_um": 0.4, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [1, 2]},
        {"name": "Top cladding", "material": "SiO2 (Glass) - Palik", "thickness_um": 1.0, "role": "background", "gds_layer": 0, "conformal": True},
        {"name": "TFLN", "material": "LiNbO3", "thickness_um": 0.0, "role": "geometry", "gds_layer": 1},
        {"name": "Metal", "material": "Au (Gold) - CRC", "thickness_um": 0.0, "role": "geometry", "gds_layers": [4, 5]},
    ],
    "Custom / start empty": [
        {"name": "Layer 1", "material": "SiO2 (Glass) - Palik", "thickness_um": 0.0, "role": "background", "gds_layer": 0},
        {"name": "Exported cross-section", "material": "Si (Silicon) - Palik", "thickness_um": 0.0, "sidewall_angle_deg": 90.0, "role": "geometry", "gds_layers": [1, 2]},
        {"name": "Layer 3", "material": "LiNbO3", "thickness_um": 0.0, "role": "background", "gds_layer": 0},
        {"name": "Metal", "material": "Au (Gold) - CRC", "thickness_um": 0.0, "role": "geometry", "gds_layers": [4, 5]},
    ],
}


def default_stack(preset: str = "TFLN on SiO2") -> list[dict[str, Any]]:
    """Return an independent editable copy of a material-stack preset."""
    stack = deepcopy(STACK_PRESETS.get(preset, STACK_PRESETS["TFLN on SiO2"]))
    for row in stack:
        row.setdefault("mesh_factor", 0.1 if row.get("role") == "geometry" else 0.2)
        row.setdefault("mesh_order", 3 if bool(row.get("conformal", False)) else 2)
    return stack


SUPPORTED_ADJOINT_COMPONENT_KINDS = frozenset(
    {"Grating coupler", "GC-SOI", "1x2 MMI"}
)
GRATING_ALIGNMENT_PARAMETERS = frozenset({"angle_theta", "fiber_offset"})


_EXACT_PARAMETER_EXCLUSIONS = frozenset(
    {
        "N",
        "target_length",  # In GC-SOI this only selects ceil(target_length/pitch).
        "output_length",  # Adjusted internally to keep MMI receiver planes fixed.
        "port_sep",  # Would move the fixed upper/lower receiver planes in Y.
        "layer",
        "datatype",
        "slab_layer",
        "slab_datatype",
        "etched_layer",
        "etched_datatype",
        "tolerance",
        "h_total",
        "etch_depth",
        "input_reference_before_taper_um",
        "fdtd_port_clearance_um",
        "fdtd_port_offset_from_waveguide_end_um",
        "waveguide_total_power_before_mode_um",
        "waveguide_monitor_span_um",
        "waveguide_effective_index",
        "waveguide_neff_tolerance",
        "waveguide_mode_search_count",
    }
)


_EXCLUDED_PARAMETER_FRAGMENTS = (
    "fiber",
    "source",
    "monitor",
    "port_",
    "wavelength",
    "material",
    "mesh",
    "index",
    "neff",
    "layer",
    "datatype",
    "tolerance",
    "resolution",
    "points",
    "order",
)


def _is_nonempty_apodization(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    try:
        return bool(len(value))
    except Exception:
        return False


def adjoint_optimizable_component_parameters(
    component: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return continuous JSON geometry parameters accepted by shape adjoint.

    Integer values are intentionally excluded even when their component spec
    presents them as numeric.  Changing a polygon/tooth count makes the shape
    derivative discontinuous.  GC-SOI's period count is therefore derived once
    from the nominal design and frozen by the notebook generator.
    """

    kind = str(component.get("kind", ""))
    if kind not in SUPPORTED_ADJOINT_COMPONENT_KINDS:
        return []
    params = component.get("params", {})
    specs = COMPONENT_SPECS.get(kind, {})
    apodized = _is_nonempty_apodization(params.get("fill_factors"))
    result: list[dict[str, Any]] = []
    for key, value in params.items():
        if isinstance(value, bool) or isinstance(value, int) or not isinstance(value, float):
            continue
        spec = specs.get(key, [])
        if spec and str(spec[0]).lower() != "float":
            continue
        lower = str(key).lower()
        if key in _EXACT_PARAMETER_EXCLUSIONS or lower in {
            str(item).lower() for item in _EXACT_PARAMETER_EXCLUSIONS
        }:
            continue
        # Embedded ``gc_*`` controls belong to optional I/O couplers around an
        # MMI, not to the symmetric MMI being optimized.
        if lower.startswith("gc_"):
            continue
        is_grating_alignment = (
            kind in {"Grating coupler", "GC-SOI"}
            and lower in {"fiber_offset", "angle_theta"}
        )
        if not is_grating_alignment and any(
            fragment in lower for fragment in _EXCLUDED_PARAMETER_FRAGMENTS
        ):
            continue
        if apodized and lower in {"fill_factor", "duty_cycle"}:
            # A non-empty per-tooth array overrides the scalar in both GDS
            # builders.  Advertising the ignored scalar would be misleading.
            continue
        numeric = float(value)
        if not math.isfinite(numeric):
            continue
        result.append(
            {
                "parameter": str(key),
                "label": sweep_parameter_label(str(key)),
                "value_type": "float",
                "nominal": numeric,
                "initial": numeric,
            }
        )

    priority = {
        "pitch": 0,
        "duty_cycle": 1,
        "fill_factor": 1,
        "angle_theta": 2,
        "fiber_offset": 3,
        "mmi_length": 4,
        "mmi_width": 5,
        "taper_width": 6,
        "taper_L": 7,
        "wg_width": 8,
        "radius": 9,
        "y_span": 10,
        "port_sep": 11,
    }
    return sorted(
        result,
        key=lambda item: (priority.get(str(item["parameter"]), 100), str(item["label"])),
    )


def validate_parameter_bounds(parameter: str, minimum: float, maximum: float) -> None:
    lower = parameter.lower()
    if maximum <= minimum:
        raise ValueError(f"{sweep_parameter_label(parameter)} maximum must be greater than its minimum.")
    if lower in {"fill_factor", "duty_cycle"} and not (
        0.0 < minimum < maximum < 1.0
    ):
        raise ValueError(
            f"{sweep_parameter_label(parameter)} bounds must remain strictly between 0 and 1."
        )
    positive_tokens = (
        "pitch",
        "width",
        "length",
        "radius",
        "span",
        "gap",
        "sep",
        "taper_l",
    )
    if any(token in lower for token in positive_tokens) and minimum <= 0.0:
        raise ValueError(f"{sweep_parameter_label(parameter)} must remain greater than zero.")
    if lower.endswith("angle_deg") or lower in {"alpha_t"}:
        if minimum <= 0.0 or maximum >= 180.0:
            raise ValueError(
                f"{sweep_parameter_label(parameter)} bounds must remain between 0 and 180 degrees."
            )
    if lower == "angle_theta" and not (0.0 <= minimum < maximum < 90.0):
        raise ValueError(
            "Angle theta bounds must remain at least 0 and below 90 degrees."
        )
    if lower in {"taper_power", "taper_exponent"} and minimum <= 0.0:
        raise ValueError(f"{sweep_parameter_label(parameter)} must remain greater than zero.")


def normalize_lumerical_optimization_spec(
    component: dict[str, Any],
    rows: Iterable[dict[str, Any]],
    *,
    center_wavelength_um: float,
    bandwidth_nm: float,
    wavelength_points: int = 7,
    max_iterations: int = 30,
) -> dict[str, Any]:
    """Validate the first-page optimization choices and return stable JSON.

    The initial value is always read from the component, not trusted from the
    dialog row.  That makes an exported parameter patch directly applicable to
    the same component JSON object.
    """

    kind = str(component.get("kind", ""))
    if kind not in SUPPORTED_ADJOINT_COMPONENT_KINDS:
        raise ValueError(
            "Shape-adjoint optimization supports Grating coupler, GC-SOI, and 1x2 MMI components."
        )
    eligible = {
        str(item["parameter"]): item
        for item in adjoint_optimizable_component_parameters(component)
    }
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in rows:
        parameter = str(raw.get("parameter", "")).strip()
        if parameter not in eligible:
            raise ValueError(
                f"{parameter or 'Selected parameter'} is not an available continuous adjoint optimization parameter."
            )
        if parameter in seen:
            raise ValueError(f"Optimization parameter {parameter!r} was selected more than once.")
        seen.add(parameter)
        try:
            minimum = float(raw.get("minimum", raw.get("min")))
            maximum = float(raw.get("maximum", raw.get("max")))
        except (TypeError, ValueError):
            raise ValueError(
                f"{eligible[parameter]['label']} needs finite numeric minimum and maximum bounds."
            ) from None
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError(f"{eligible[parameter]['label']} bounds must be finite.")
        validate_parameter_bounds(parameter, minimum, maximum)
        initial = float(component.get("params", {}).get(parameter))
        if initial < minimum - 1e-12 or initial > maximum + 1e-12:
            raise ValueError(
                f"Current {eligible[parameter]['label']} value {initial:.9g} is outside "
                f"the selected [{minimum:.9g}, {maximum:.9g}] bounds."
            )
        normalized.append(
            {
                "parameter": parameter,
                "label": str(eligible[parameter]["label"]),
                "initial": initial,
                "minimum": minimum,
                "maximum": maximum,
            }
        )
    if not normalized:
        raise ValueError("Select at least one continuous parameter to optimize.")
    # tooth = pitch*fill and gap = pitch*(1-fill), so the extremes are at the bounds.
    check_grating_features(component, [dict(parameter=row["parameter"],
                                            values=[row["minimum"], row["maximum"]]) for row in normalized])

    if kind == "1x2 MMI":
        # These parameters change the total longitudinal footprint in the GDS
        # builder.  The adjoint parameterization shortens/lengthens the final
        # straight by the opposite amount so fixed upper/lower receiver ports
        # remain embedded in the access guides for every combined bound.
        compensated = {
            "input_length",
            "input_taper_length",
            "mmi_length",
            "output_taper_length",
        }
        maximum_total_increase = sum(
            max(0.0, float(row["maximum"]) - float(row["initial"]))
            for row in normalized
            if str(row["parameter"]) in compensated
        )
        output_length = float(component.get("params", {}).get("output_length", 0.0))
        if output_length - maximum_total_increase <= 0.0:
            raise ValueError(
                "The combined upper bounds would consume the complete MMI output straight while "
                "keeping the receiver planes fixed. Reduce the longitudinal bounds so the "
                "compensated output_length remains greater than zero."
            )

    center = float(center_wavelength_um)
    bandwidth = float(bandwidth_nm)
    if not math.isfinite(center) or center <= 0.0:
        raise ValueError("Center wavelength must be a finite value greater than zero.")
    if not math.isfinite(bandwidth) or bandwidth < 0.0:
        raise ValueError("Optimization bandwidth must be finite and non-negative.")
    points = int(wavelength_points)
    if bandwidth == 0.0:
        points = 1
    elif points < 2:
        raise ValueError("A nonzero optimization bandwidth needs at least two wavelength points.")
    if points < 1 or points > 1001:
        raise ValueError("Objective wavelength points must be between 1 and 1001.")
    iterations = int(max_iterations)
    if iterations < 1 or iterations > 10000:
        raise ValueError("Maximum optimizer iterations must be between 1 and 10000.")
    start_um = center - 0.0005 * bandwidth
    stop_um = center + 0.0005 * bandwidth
    if start_um <= 0.0:
        raise ValueError("The requested bandwidth extends to a non-positive wavelength.")

    params = component.get("params", {})
    if kind == "GC-SOI":
        pitch = float(params.get("pitch", 0.0))
        target_length = float(params.get("target_length", 0.0))
        if pitch <= 0.0 or target_length <= 0.0:
            raise ValueError("GC-SOI pitch and target_length must be positive before optimization.")
        fixed_period_count = int(math.ceil(target_length / pitch))
    elif kind == "Grating coupler":
        fixed_period_count = int(params.get("N", 0))
        if fixed_period_count < 1:
            raise ValueError("The grating coupler must contain at least one fixed period.")
    else:
        fixed_period_count = None

    objective_kind = (
        "grating_coupling_efficiency"
        if kind in {"Grating coupler", "GC-SOI"}
        else "mmi_top_output_over_input"
    )
    objective_description = (
        "Fiber-source to waveguide-receiver coupling efficiency"
        if kind in {"Grating coupler", "GC-SOI"}
        else "Top/upper output branch power divided by input power"
    )
    alignment_parameters = [
        str(row["parameter"])
        for row in normalized
        if str(row["parameter"]) in GRATING_ALIGNMENT_PARAMETERS
    ]
    adjoint_geometry_parameters = [
        str(row["parameter"])
        for row in normalized
        if str(row["parameter"]) not in GRATING_ALIGNMENT_PARAMETERS
    ]
    return {
        "version": 1,
        "engine": "LumOpt",
        "method": (
            "3D GPU alignment + shape adjoint"
            if alignment_parameters else "3D shape adjoint"
        ),
        "component_uid": int(component.get("uid", 0)),
        "component_kind": kind,
        "parameters": normalized,
        "alignment_parameters": alignment_parameters,
        "adjoint_geometry_parameters": adjoint_geometry_parameters,
        "fixed_topology": True,
        "fixed_period_count": fixed_period_count,
        "objective": {
            "kind": objective_kind,
            "description": objective_description,
            "center_wavelength_um": center,
            "bandwidth_nm": bandwidth,
            "wavelength_start_um": start_um,
            "wavelength_stop_um": stop_um,
            "wavelength_points": points,
            "linear_power": True,
            "target": 1.0 if kind in {"Grating coupler", "GC-SOI"} else 0.5,
            "validation_outputs": (
                []
                if kind in {"Grating coupler", "GC-SOI"}
                else [
                    "lower_output_over_input",
                    "total_output_over_input",
                    "upper_lower_imbalance",
                ]
            ),
        },
        "optimizer": {
            "algorithm": "L-BFGS-B",
            "max_iterations": iterations,
            "alignment_algorithm": "L-BFGS-B finite-difference forward solves",
            "alignment_max_iterations": min(iterations, 20),
            "pgtol": 1e-5,
            "ftol": 1e-5,
        },
        "parameterized_geometry": {
            "class": "Parametrization",
            "fallback_class": "ParameterizedGeometry",
            "finite_difference_step": 1e-3,
            "interpolation": "nominal-centered piecewise-linear fixed-topology polygons",
        },
        "optimization_mesh_um": 0.05,
        "opt_fields_monitor": "opt_fields",
        "resource_mode": "GPU",
        "postprocessing_resource": "CPU",
        "store_all_simulations": False,
        "save_each_fsp": False,
    }


# Keys refer to the app's named films, never to a mutable table row number.
STACK_OVERRIDES = {
    "box_thickness_um": ({"SiO2 BOX", "Bottom SiO2", "SiO2"}, "thickness_um"),
    "ln_thickness_um": ({"Exported TFLN cross-section", "TFLN", "Layer 3"}, "thickness_um"),
    "etch_depth_um": ({"Exported TFLN cross-section", "Exported cross-section"}, "etch_depth_um"),
}
STACK_ALIASES = {"Custom": "Custom / start empty"}


def resolve_stack(stack):
    """Expand a validated preset or layer array without changing shared defaults."""
    if isinstance(stack, list):
        return deepcopy(stack)
    spec = {"preset": stack} if isinstance(stack, str) else stack
    preset = STACK_ALIASES.get(spec["preset"], spec["preset"])
    rows = deepcopy(STACK_PRESETS[preset])
    for key, value in spec.items():
        if key == "preset":
            continue
        names, field = STACK_OVERRIDES[key]
        candidates = [row for row in rows if row["name"] in names]
        if len(candidates) != 1:
            raise ValueError(f"{key} requires one matching layer in {preset}")
        candidates[0][field] = value
    return rows


# Layout X, Y, Z in crystal coordinates. The diagonal material tensor fixes
# the extraordinary axis. Use right-handed cyclic axes with +cut facing up.
CRYSTAL_AXES = {"X": "YZX", "Y": "ZXY", "Z": "XYZ"}


def propagation_direction(cut: str, orientation_deg: float) -> str:
    """Express the device's rotated local +X axis in the exporter crystal frame."""
    angle = orientation_deg % 360
    quadrant = round(angle / 90)
    if not math.isclose(angle, quadrant * 90, rel_tol=0, abs_tol=1e-8):
        raise ValueError("A signed crystal axis requires a rotation in multiples of 90 degrees")
    return ("+" if quadrant % 4 < 2 else "-") + CRYSTAL_AXES[cut][quadrant % 2]


GRATING_REPORTS = ("coupling_efficiency_db", "waveguide_total_transmission_db",
                   "bandwidth_1db", "bandwidth_3db", "fiber_mode_reflection")
PORT_REPORTS = ("transmission", "reflection")
REPORTS = {
    **{kind: PORT_REPORTS for kind in ("Straight", "Euler bend", "S-bend", "Taper",
                                      "MZI + CPW modulator", "MZI + segmented-electrode modulator")},
    "Ring + feedline": PORT_REPORTS,
    "Linear edge coupler": PORT_REPORTS + ("rib_taper_transmission",),
    "Exponential edge coupler": PORT_REPORTS + ("rib_taper_transmission",),
    "Grating coupler": GRATING_REPORTS,
    "GC-SOI": GRATING_REPORTS,
    "1x2 MMI": ("output_1_over_input", "output_2_over_input", "total_output_over_input"),
    # Coupler-only solve plus calibration, selected by ring_model in the spec.
    "ring_model": ("through_power", "coupled_power", "estimated_loaded_q", "estimated_fsr_nm"),
    "fde": ("Z0_ohm", "neff", "ng", "loss_db_per_m", "loss_db_per_cm"),
    "fdtd": ("S11", "S11_power", "S11_phase_deg", "S21", "S21_power", "S21_phase_deg"),
}
