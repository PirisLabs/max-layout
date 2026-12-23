"""Compile one automatic-port optical device to a self-contained local lumapi driver."""
from __future__ import annotations

from copy import deepcopy
import math
import pprint
import textwrap

from .. import lumerical as lum
from ..simulation_components import (
    automatic_waveguide_port_span_um, optical_export_settings,
)
from ..constants import LINEAR_SLAB_ETCH_KIND
from ..optical_domain import domain_state, soi_padding
from ..simulation_settings import DEFAULTS
from .capabilities import GRATING, TFLN
from . import measurements
from .layout import check_geometry_inputs


def _check_grating(parent, params):
    effective = parent["params"]
    if parent["kind"] == GRATING:
        _check_polygon_budget(effective)
    else:
        # Match the SOI annular sampling bound before allocating polygon arrays.
        count = math.ceil(effective["target_length"] / effective["pitch"])
        angle = 2 * math.asin(0.5 * effective["y_span"] / effective["radius"])
        outer = effective["radius"] + (count + 1) * effective["pitch"] + effective["L_extra"]
        spacing = max(0.02, math.sqrt(effective["tolerance"]))
        samples = max(32, min(2048, math.ceil(outer * angle / spacing)))
        if count > 1000 or (count + 2) * 2 * samples > 250000:
            raise ValueError("GC-SOI exceeds the offline polygon budget")
    if effective["excitation_type"] == "fiber_mode" and any(k.startswith("gaussian_") for k in params):
        raise ValueError("Gaussian parameters require gaussian_beam excitation")
    factor = "fill_factor" if parent["kind"] == GRATING else "duty_cycle"
    if effective["fill_factors"] and factor in params:
        raise ValueError(f"Choose {factor} or fill_factors")
    minima = {
        "waveguide_monitor_span_um": automatic_waveguide_port_span_um(parent),
        "gaussian_input_monitor_span_scale": 1.0,
        "gaussian_waist_radius_um": 0.001,
        "gaussian_source_span_um": 0.001,
        "fiber_power_monitor_below_source_um": 0.001,
    }
    for key, floor in minima.items():
        if key in params and params[key] < floor:
            raise ValueError(f"{key} must be at least {floor} for automatic placement")


def _check_polygon_budget(effective):
    # Bound polygon expansion before invoking the native geometry backend.
    if effective["N"] > 1000 or effective["tolerance"] < 1e-6:
        raise ValueError("Compiler limits require N <= 1000 and tolerance >= 0.000001 µm")
    if effective["alpha_t"] < 1e-6:
        raise ValueError("alpha_t too small for the grating geometry builder")
    radius = (effective["taper_L"] + effective["N"] * effective["pitch"] +
              effective["L_extra"] + effective["wg_width"] /
              (2 * math.sin(math.radians(effective["alpha_t"] / 2))))
    if radius > 100000 or effective["N"] * math.sqrt(radius / effective["tolerance"]) > 250000:
        raise ValueError("Grating exceeds the offline polygon budget")


def prepare_scene(spec, design):
    parent = next(c for c in design.components if c["uid"] == design.target_uid)
    kind = parent["kind"]
    effective = parent["params"]
    check_geometry_inputs(design.components)
    if kind in {GRATING, "GC-SOI"}:
        _check_grating(parent, spec["components"][0].get("params", {}))
    configuration = {**DEFAULTS, "dimension": "3D", "resource_mode": "GPU",
                     "run_after_build": False, **optical_export_settings(parent)}
    stack = spec["stack"]
    preset = stack.get("preset") if isinstance(stack, dict) else stack
    allowed = {configuration.get("stack_preset", TFLN)}
    if kind == "1x2 MMI":
        allowed.add(TFLN)
    if not isinstance(preset, str) or preset not in allowed:
        raise ValueError(f"{kind} requires a preset from {sorted(allowed)} or its overrides")
    layers = design.material_stack
    if kind == GRATING:
        for layer, default in zip(layers, configuration["material_stack"]):
            layer["mesh_factor"] = default["mesh_factor"]
    films = [r for r in layers if r["role"] == "geometry" and r["thickness_um"] > 0]
    if kind == "GC-SOI":
        if [effective["slab_layer"], effective["etched_layer"]] != [1, 2]:
            raise ValueError("GC-SOI requires slab layer 1 and etched layer 2")
        if (len(films) != 2 or not math.isclose(sum(r["thickness_um"] for r in films), effective["h_total"])
                or not math.isclose(films[1]["thickness_um"], effective["etch_depth"])):
            raise ValueError("GC-SOI h_total and etch_depth must match the silicon stack")
    if kind == LINEAR_SLAB_ETCH_KIND:
        rib = effective["rib_tfln_thickness"]
        if (not math.isclose(films[0]["thickness_um"], rib + effective["slab_tfln_thickness"])
                or not math.isclose(films[0]["etch_depth_um"], rib)):
            raise ValueError("Linear Slab Etch rib and slab thicknesses must match the stack")
    inputs = {k: v for k, v in design.simulation.items() if k not in {"domain", "target", "propagation_direction"}}
    if "ring_model" in spec:
        inputs.pop("simulation_time_fs", None)  # Applies to the reduced solve only.
    inputs.update(spec["wavelength"])
    from .topology import prepare
    components = prepare(spec, design)
    if kind in {"Linear edge coupler", "Exponential edge coupler"}:
        film = films[0]
        film.update(gds_layers=[effective["layer"]], slab_gds_layers=[effective["slab_layer"]],
                    slab_extent="geometry")
    included = lum.available_geometry_layers(components)
    configuration.update(inputs, stack_preset=preset, material_stack=layers, project_file="design.fsp",
                         scope_uids=[c["uid"] for c in components], scope_label=kind,
                         included_layers=[list(pair) for pair in included], include_ports=True)
    if configuration.get("official_gc_domain"):
        state = domain_state(components, set(included), layers, {})
        padding = soi_padding(parent, state, inputs["wavelength_start_um"])
        configuration.update(domain_padding_um=padding, xy_padding_um=padding["x_min"],
                             z_padding_um=padding["z_min"])
    return components, configuration, inputs


def checked_payload(components, configuration, inputs):
    payload = lum.simulation_payload(components, configuration)
    for key, value in inputs.items():
        if payload["SETTINGS"].get(key) != value:
            raise ValueError(f"{key}={value!r} unsupported. Optical exporter uses {payload['SETTINGS'].get(key)!r}")
    kind = components[0]["kind"]
    ports = payload["PORTS"]
    mapped = [p["parent_port_name"] for p in ports if p.get("parent_port_name")]
    expected = [c["simulation_parent_port"] for c in components if c["kind"] == "FDTD port"
                and c.get("simulation_parent_port")]
    if kind not in {"Grating coupler", "GC-SOI"} and len(expected) < 2:
        raise ValueError("Require a source and receiver")
    complete = (bool(payload["GEOMETRY"]) and mapped == expected
                and all(p.get("enabled", True) for p in ports))
    if kind in {GRATING, "GC-SOI"}:
        gaussian = components[0]["params"]["excitation_type"] == "gaussian_beam"
        complete = (complete and payload["GRATING_ANALYSIS"] and len(payload["MONITORS"]) == 2
                    and len(payload["GAUSSIAN_SOURCES"]) == int(gaussian)
                    and len(ports) == (1 if gaussian else 2))
    elif kind == "1x2 MMI":
        complete = complete and payload["MMI_ANALYSIS"] and len(payload["MONITORS"]) == 2
    if not complete:
        details = "; ".join(payload["EXPORT_WARNINGS"])
        device = "grating" if kind == GRATING else kind
        raise ValueError(f"Incomplete {device} export" + (f": {details}" if details else ""))
    active = {n for row in payload["MATERIAL_STACK"] if row["role"] == "geometry" and row["thickness_um"] > 0
              for n in row.get("gds_layers", []) + row.get("slab_gds_layers", [])}
    exported = {g["layer"] for g in payload["GEOMETRY"]}
    if not exported & active or (kind in {GRATING, "GC-SOI", LINEAR_SLAB_ETCH_KIND} and exported - active):
        raise ValueError(f"{kind} layers must map to the active device film")
    x0, y0, x1, y1 = payload["BOUNDING_BOX_UM"]
    padding = payload["SETTINGS"]["domain_padding_um"]
    x0 -= padding["x_min"]
    x1 += padding["x_max"]
    y0 -= padding["y_min"]
    y1 += padding["y_max"]
    for port in ports:
        if port.get("plane normal") != "Z" and abs(math.remainder(port["outward_orientation_deg"], 90)) > 1e-6:
            raise ValueError(f'{port["name"]} requires an axis-aligned FDTD port (multiple of 90°)')
        if not port.get("parent_port_name"):
            continue  # An angled fiber axis is referenced to the cladding.
        x, y = port["center"]
        if not (x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6):
            raise ValueError(f'{port["name"]} is outside the padded device bounds after placement')
    return payload


def solver_payload(spec, design, payload):
    """Select the model to solve and stop measurements that no practical run can produce."""
    if "ring_model" in spec:
        from .ring_model import coupler_payload
        payload = coupler_payload(spec, design, deepcopy(payload))
    cost = payload["SETTINGS"].get("optical_cost")
    if (cost and cost["gpu_hours_at_time_limit"] > lum.MAX_OPTICAL_GPU_HOURS
            and any(key in spec for key in ("report", "sweep", "optimization"))):
        raise ValueError(payload["EXPORT_WARNINGS"][-1] +
                         " Remove the requested results to export the project for inspection only.")
    return payload


def compile_payload(spec, design):
    return solver_payload(spec, design, checked_payload(*prepare_scene(spec, design)))


_DRIVER = """
if __name__ == "__main__":
    import argparse
    import tempfile
    from pathlib import Path

    parser = argparse.ArgumentParser(allow_abbrev=False, description="Build an FSP, including licensed port-mode calculations.")
    parser.add_argument("--run", action="store_true", help="Also solve and extract supported measurements")
    parser.add_argument("--cpu", action="store_true", help="Solve on CPU instead of GPU")
    parser.add_argument("--refine-mesh", action="store_true", help="Run a finer grid for comparison")
    parser.add_argument("--compare", type=Path, help="Baseline report.json from this driver")
    parser.add_argument("--tolerance", type=float, help="Maximum absolute change in each requested metric")
    options = parser.parse_args()
    import hashlib
    import json
    driver_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    baseline = None
    if options.compare is not None or options.tolerance is not None:
        import math
        if not (options.refine_mesh and options.compare and options.tolerance is not None
                and math.isfinite(options.tolerance) and options.tolerance >= 0 and INPUT_SPEC.get("report")):
            parser.error("Use --run --refine-mesh --compare REPORT --tolerance ABS with requested reports")
        baseline = json.loads(options.compare.read_text())
        if (baseline.get("driver_sha256") != driver_digest or baseline.get("status") != "solved"
                or baseline.get("refined_mesh") is not False):
            parser.error("Expected a solved baseline from this same driver at the original mesh")
    cost = SETTINGS.get("optical_cost")
    if options.run and cost and cost["gpu_hours_at_time_limit"] > MAX_GPU_HOURS:
        parser.error("Full 3D solve blocked. " + EXPORT_WARNINGS[-1])
    SETTINGS["run_after_build"] = options.run
    # Building needs no GPU. Only a GPU solve should require one.
    if options.refine_mesh:
        if not options.run:
            parser.error("--refine-mesh needs --run")
        if SETTINGS["mesh_accuracy"] == 8 and not any(
                row["mesh_factor"] > 0 and row["thickness_um"] > 0 and row["role"] == "geometry"
                for row in MATERIAL_STACK):
            parser.error("No finer grid available for this automatic mesh")
        SETTINGS["mesh_accuracy"] = min(8, SETTINGS["mesh_accuracy"] + 1)
        for row in MATERIAL_STACK:
            row["mesh_factor"] *= 0.75
    if options.cpu or not options.run:
        SETTINGS["resource_mode"] = "CPU"
    REMOTE_WORK = tempfile.mkdtemp(prefix="design-", dir=str(Path.cwd()))
    print("Output directory", REMOTE_WORK, flush=True)
    if INPUT_SPEC.get("report") and not SETTINGS["run_after_build"]:
        print("Reports deferred until --run", INPUT_SPEC["report"])
    try:
"""

_SOLVE = """
if SETTINGS["run_after_build"]:
    fdtd.run("FDTD", resource_mode)
    try:
        _require_decay(fdtd)
    except Exception as exc:
        failure = dict(status="not_converged", reason=str(exc),
                       simulation_time_fs=SETTINGS["simulation_time_fs"])
        Path(REMOTE_WORK, "report.json").write_text(json.dumps(failure, indent=2))
        raise
"""

_SAVED = """
print("FSP file:", REMOTE_PROJECT_FILE if SETTINGS["run_after_build"] else REMOTE_INSPECTION_PROJECT_FILE)
"""

_CLOSE = """
    finally:
        if globals().get("fdtd") is not None:
            fdtd.close()
"""


_REPORT = """
measurements = GRATING_RESULT_ARRAYS
target = float(measurements["target_wavelength_m"][0])
index = int(np.argmin(abs(measurements["wavelength_m"] - target)))
values = {
    "coupling_efficiency_db": measurements["fiber_coupling_db"][index],
    "waveguide_total_transmission_db": measurements["waveguide_total_transmission_db"][index],
    "bandwidth_1db": measurements["bandwidth_1db_nm"],
    "bandwidth_3db": measurements["bandwidth_3db_nm"],
    "fiber_mode_reflection": measurements["fiber_mode_reflection_at_target"],
}
report = {"sample_nm": float(measurements["wavelength_m"][index]) * 1e9}
for name in INPUT_SPEC.get("report", []):
    value = float(values[name])
    report[name] = value if np.isfinite(value) else None
"""


_MMI_REPORT = """
if INPUT_SPEC.get("report"):
    report = {"sample_nm": float(wavelength_m[target_index]) * 1e9}
    values = {"output_1_over_input": output_1_over_input,
              "output_2_over_input": output_2_over_input,
              "total_output_over_input": total_output_over_input}
    for name in INPUT_SPEC["report"]:
        value = float(values[name][target_index])
        report[name] = value if np.isfinite(value) else None
"""


def compile_driver(spec, payload):
    source = '''"""Max Layout optical simulation. Edit geometry in the input JSON and recompile.
Run without arguments to build and save only. Use --run to solve and measure.
Requires NumPy and a licensed Lumerical installation with lumapi on sys.path.
Install Matplotlib for MMI analysis.
"""
'''
    for key, value in {"INPUT_SPEC": spec, "MAX_GPU_HOURS": lum.MAX_OPTICAL_GPU_HOURS, **payload}.items():
        source += f"\n{key} = {pprint.pformat(value, width=112, compact=True, sort_dicts=False)}\n"
    solve = lum._SWITCH_TO_CPU_ANALYSIS_REMOTE + "\nsave_verified_project()\n"
    if payload["GRATING_ANALYSIS"]:
        solve += lum._GRATING_ANALYSIS_REMOTE + "\n" + _REPORT
    elif payload["MMI_ANALYSIS"]:
        solve += lum._MMI_ANALYSIS_REMOTE + "\n" + _MMI_REPORT
    elif spec.get("report"):
        if len(payload["PORTS"]) != 2:
            raise ValueError("Modal transmission and reflection require exactly two ports")
        if "ring_model" in payload["SETTINGS"]:
            from .ring_model import MODEL
            solve += MODEL
        else:
            solve += measurements.OPTICAL
    solve += measurements.FINALIZE
    runtime = "\n".join((measurements.START, lum._BUILD_CELL, lum._REMOTE_RESOURCE_AND_SAVE,
                         _SOLVE, textwrap.indent(solve, "    "), _SAVED))
    source += _DRIVER + textwrap.indent(runtime, "        ") + _CLOSE
    compile(source, "design.py", "exec")
    return source
