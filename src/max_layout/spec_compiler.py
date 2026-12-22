"""Compile a single TFLN grating to a self-contained local lumapi driver."""
from __future__ import annotations

import math
import pprint
import textwrap

from . import lumerical as lum
from .simulation_components import (
    ComponentFactory, automatic_waveguide_port_span_um, grating_lumerical_export_settings,
)
from .simulation_settings import resolve_stack
from .spec_validation import SpecValidator


def _prepare(spec, *, warnings=None):
    """Validate before creating geometry. Reject unsupported requests explicitly."""
    issues = SpecValidator().issues(spec, warnings=warnings)
    if issues:
        raise ValueError("\n".join(f"{i['path']}: {i['message']}" for i in issues))
    for key in ("sweep", "optimization", "objects"):
        if key in spec:
            raise ValueError(f"{key} is unsupported by the single-grating compiler")
    sim = spec.get("simulation", {})
    if sim.get("domain") != "optical":
        raise ValueError("A simulation with domain optical is required")
    if len(spec["components"]) != 1 or spec["components"][0]["kind"] != "Grating coupler":
        raise ValueError("Expected exactly one Grating coupler")
    stack = spec["stack"]
    preset = stack.get("preset") if isinstance(stack, dict) else stack
    if preset != "TFLN on SiO2":
        raise ValueError("Only the TFLN on SiO2 preset and its overrides are supported")

    item = spec["components"][0]
    factory = ComponentFactory()
    parent = factory.make_component(item["kind"], **item.get("position", dict(x=0, y=0)))
    parent.update(orientation_deg=item.get("orientation_deg", 0), mirrored=item.get("mirrored", False))
    params = item.get("params", {})
    for key in ("layer", "waveguide_layer", "datatype", "waveguide_datatype"):
        if key in params and params[key] != parent["params"][key]:
            raise ValueError(f"{key} is fixed to {parent['params'][key]} by the grating geometry builder")
    parent["params"].update(params)
    effective = parent["params"]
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
    if effective["excitation_type"] == "fiber_mode" and any(k.startswith("gaussian_") for k in params):
        raise ValueError("Gaussian parameters require gaussian_beam excitation")
    if effective["fill_factors"] and "fill_factor" in params:
        raise ValueError("Choose fill_factor or fill_factors")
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
    configuration = grating_lumerical_export_settings({})
    layers = resolve_stack(stack)
    for layer, default in zip(layers, configuration["material_stack"]):
        layer["mesh_factor"] = default["mesh_factor"]
    active = {n for row in layers if row["role"] == "geometry" and row["thickness_um"] > 0
              for n in row["gds_layers"]}
    if not {effective["layer"], effective["waveguide_layer"]} <= active:
        raise ValueError("Grating and waveguide layers must map to the active TFLN film")
    inputs = {k: v for k, v in sim.items() if k not in {"domain", "target", "propagation_direction"}}
    inputs.update(spec["wavelength"])
    configuration.update(inputs, material_stack=layers, project_file="design.fsp")
    return factory, parent, configuration, inputs


def check_compiler_support(spec):
    """Verify the complete offline export, including geometry and generated syntax."""
    compile_spec(spec)


def compile_payload(spec, *, warnings=None):
    factory, parent, configuration, inputs = _prepare(spec, warnings=warnings)
    factory.components.append(parent)
    factory.components.extend(factory.automatic_simulation_companions(parent))
    payload = lum.simulation_payload(factory.components, configuration)
    for key, value in inputs.items():
        if payload["SETTINGS"].get(key) != value:
            raise ValueError(f"{key}={value!r} unsupported. Grating exporter uses {payload['SETTINGS'].get(key)!r}")
    if not payload["GEOMETRY"] or not payload["GRATING_ANALYSIS"]:
        details = "; ".join(payload["EXPORT_WARNINGS"])
        raise ValueError("Incomplete grating export" + (f": {details}" if details else ""))
    return payload


_DRIVER = """
if __name__ == "__main__":
    import argparse
    import tempfile
    from pathlib import Path

    parser = argparse.ArgumentParser(allow_abbrev=False, description="Build an FSP, including licensed port-mode calculations.")
    parser.add_argument("--run", action="store_true", help="Also solve and extract grating measurements")
    parser.add_argument("--cpu", action="store_true", help="Solve on CPU instead of GPU")
    options = parser.parse_args()
    SETTINGS["run_after_build"] = options.run
    # Building needs no GPU. Only a GPU solve should require one.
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
if INPUT_SPEC.get("report"):
    Path(REMOTE_WORK, "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)
"""


def compile_spec(spec, *, warnings=None):
    payload = compile_payload(spec, warnings=warnings)
    if warnings is not None:
        warnings.extend(dict(path="export", message=w) for w in payload["EXPORT_WARNINGS"])
    source = '''"""Max Layout grating. Edit geometry in the input JSON and recompile.
Run without arguments to build and save only. Use --run to solve and measure.
Requires NumPy and a licensed Lumerical installation with lumapi on sys.path.
"""
'''
    for key, value in {"INPUT_SPEC": spec, **payload}.items():
        source += f"\n{key} = {pprint.pformat(value, width=112, compact=True, sort_dicts=False)}\n"
    solve = "\n".join((lum._SWITCH_TO_CPU_ANALYSIS_REMOTE, "save_verified_project()",
                       lum._GRATING_ANALYSIS_REMOTE, _REPORT))
    runtime = "\n".join((lum._BUILD_CELL, lum._REMOTE_RESOURCE_AND_SAVE,
                         _SOLVE, textwrap.indent(solve, "    "), _SAVED))
    source += _DRIVER + textwrap.indent(runtime, "        ") + _CLOSE
    compile(source, "design.py", "exec")
    return source
