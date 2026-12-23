#!/usr/bin/env python3
"""Generate engineering input and editor output schemas and a catalog without loading Qt.

Run with --check to detect drift. This describes input data, not a native
project loader. Cross-field physics and sweep eligibility require the exporter.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.compiler.capabilities import compiler_support
from max_layout import parameter_metadata as metadata
from max_layout import constants as c, rf_defaults as rf, simulation_settings as settings

DRAFT = "https://json-schema.org/draft/2020-12/schema"
VERSION = 1
TEXT = {"type": "string", "minLength": 1}
NUMBER = {"type": "number"}
BOOL = {"type": "boolean"}


def obj(properties, *required):
    result = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        result["required"] = list(required)
    return result


def array(items, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum}


def ref(path):
    return {"$ref": path + ".schema.json"}


def field(value):
    types = {bool: "boolean", int: "integer", float: "number", str: "string",
             dict: "object", list: "array"}
    result = {"type": types[type(value)], "default": value}
    if isinstance(value, list) and value:
        result["items"] = {"type": types[type(value[0])]}
    return result


def parameter(kind, name, spec):
    tag, value, *options = spec
    result = field(value)
    if tag == "float" and type(value) is int:
        result["type"] = "number"
    if tag == "choice":
        choices = list(options[0])
        if kind == "Fiber port" and name == "port geometry":
            choices.append(value)  # Legacy default absent from current menu.
        result["enum"] = list(dict.fromkeys(choices))
    metadata.annotate(kind, name, result)
    if kind in {"Grating coupler", "GC-SOI"} and name in {"angle_theta", "fiber_offset"}:
        result["x-confirm-default"] = True
        result["x-evidence"] = {"domain": "optical", "target": True}
    if kind == "GC-SOI" and name == "h_total":
        result["x-evidence"] = {"domain": "optical", "target": True}
    return result


def common():
    return {"$defs": {
        "layer": {"type": "integer", "minimum": 0, "maximum": 65535},
        "position": obj({"x": NUMBER, "y": NUMBER}, "x", "y"),
        "connection": obj({"port": TEXT, "to": TEXT}, "port", "to"),
        "units": {"const": "um", "description": "Layout lengths in micrometers, angles in degrees"},
    }}


def slug_for(kind):
    if kind == "1x2 MMI":
        return "mmi_1x2"
    return re.sub("[^a-z0-9]+", "_", kind.lower().replace("+", " plus ")).strip("_")


def test_block_rules(kind, params):
    """Bind the nested parameters to the chosen source kind, including its default."""
    rf_block = kind == "RF test block"
    kinds = sorted(c.RF_COMPONENT_KINDS - {"RF test block"} if rf_block else c.PHOTONIC_COMPONENT_KINDS)
    family = "rf" if rf_block else "photonic"
    source = family + "_component_kind"
    base = family + "_base_params"
    fields = params["properties"]
    fields[source]["enum"] = kinds
    fields["sweep_parameters"].update(minItems=1, uniqueItems=True, items=TEXT)
    rule = {"oneOf": [
        obj({"values": {**array({"type": ["number", "string", "boolean"]}, 1),
                         "uniqueItems": True, "maxItems": 500}}, "values"),
        obj({"start": NUMBER, "stop": NUMBER, "step": {"type": "number", "exclusiveMinimum": 0}},
            "start", "stop", "step"),
    ]}
    fields["sweep_ranges"].update(minProperties=1, additionalProperties=rule)
    params["allOf"] = []
    for source_kind in kinds:
        condition = {"properties": {source: {"const": source_kind}}}
        if source_kind != fields[source]["default"]:
            condition["required"] = [source]
        names = sorted(c.COMPONENT_SPECS[source_kind])
        constraints = {
            base: {"$ref": slug_for(source_kind) + ".schema.json#/properties/params"},
            "sweep_parameters": {"items": {"enum": names}},
            "sweep_ranges": {"propertyNames": {"enum": names}},
        }
        params["allOf"].append({"if": condition, "then": {"properties": constraints}})


def generate_kinds(files):
    ports = settings.AUTOMATIC_PORTS
    catalog = []
    groups = {"components": [], "objects": []}
    for kind, specs in sorted(c.COMPONENT_SPECS.items()):
        slug = slug_for(kind)
        simulation = kind in c.SIMULATION_COMPONENT_KINDS
        group = "objects" if simulation else "components"
        path = f"{group}/{slug}"
        if path in files:
            raise ValueError(f"Duplicate schema path: {path}")
        legacy = kind in c.LEGACY_PHOTONIC_TEST_BLOCK_KINDS or kind == "Fiber port"
        is_rf = kind in c.RF_COMPONENT_KINDS
        utility = kind in c.MARKER_COMPONENT_KINDS or kind in {
            "Chip outline", "4-inch wafer outline", "E-beam multipass", "Boolean geometry"}
        category = "photonic"
        if simulation:
            category = "simulation"
        elif is_rf:
            category = "rf"
        elif utility:
            category = "utility"
        elif kind == "MZI + CPW module":
            category = "mixed"
        description = metadata.describe_kind(kind)
        optical = category in {"mixed", "photonic"} and "test block" not in kind.lower()
        # Manual-port devices need a project-specific check before promising a sweep.
        sweep = True if kind in ports else (None if optical else False)
        props = {
            "id": TEXT, "kind": {"const": kind},
            "params": obj({k: parameter(kind, k, v) for k, v in specs.items()}),
            "position": {"$ref": "../common.schema.json#/$defs/position"},
            "orientation_deg": NUMBER, "mirrored": BOOL,
        }
        if kind in {"Photonic test block", "RF test block"}:
            test_block_rules(kind, props["params"])
        if simulation:
            props["parent"] = TEXT
            if kind == "FDTD port":
                props["port"] = TEXT
        else:
            props["connect"] = {"$ref": "../common.schema.json#/$defs/connection"}
        files[path] = {"title": kind, "description": description, "deprecated": legacy,
                       **obj(props, "kind")}
        if not simulation:
            files[path]["not"] = {"required": ["position", "connect"]}
        groups[group].append(ref(path))
        rf_solver = rf.rf_workflow_for_component(kind) if kind in rf.RF_SIMULATABLE_COMPONENT_KINDS else None
        status = "unsupported"
        if kind in ports or rf_solver == "fde":
            status = "ready"
        elif optical or rf_solver == "fdtd":
            status = "needs_ports"

        catalog.append({
            "kind": kind, "id": slug, "category": category, "description": description,
            "schema": path + ".schema.json", "visible": not legacy, "review_status": "draft",
            "compiler": compiler_support(kind, gds=not simulation),
            "capabilities": {
                "layout": not simulation, "gds": not simulation,
                "automatic_ports": kind in ports,
                "status": status,
                "fdtd": kind in ports,
                "sweep": sweep,
                "rf_solver": rf_solver,
                "optical_ports": settings.automatic_port_names({"kind": kind, "params": c.DEFAULT_COMPONENT_VALUES[kind]}),
                **({"optical_port_rule": "input and leaf_1 through leaf_(2**N_levels)"}
                   if kind == "Cascaded MMI" else {}),
                "optimization": kind in settings.SUPPORTED_ADJOINT_COMPONENT_KINDS,
            },
        })
    if len({e["id"] for e in catalog}) != len(catalog):
        raise ValueError("Catalog identifiers must be unique")
    return catalog, groups


def rf_schema():
    per_kind = {kind: rf.default_rf_configuration(kind)
                for kind in sorted(rf.RF_SIMULATABLE_COMPONENT_KINDS)}
    positive = {"type": "number", "exclusiveMinimum": 0}
    nonnegative = {"type": "number", "minimum": 0}
    axes = ["relative_permittivity_" + axis for axis in "xyz"]
    layer = obj({
        "name": TEXT, "role": {"enum": ["dielectric", "metal"]},
        "thickness_um": nonnegative, "anisotropic": BOOL,
        "loss_tangent": nonnegative, "conductivity_s_per_m": nonnegative,
        "metal_model": TEXT, "gds_layers": array({"$ref": "../common.schema.json#/$defs/layer"}),
        **{k: positive for k in ["relative_permittivity", *axes]},
    }, "role", "thickness_um")
    layer.update({"if": {"properties": {"role": {"const": "dielectric"}}},
                  "then": {"if": {"required": ["anisotropic"], "properties": {"anisotropic": {"const": True}}},
                           "then": {"required": axes}, "else": {"required": ["relative_permittivity"]}}})
    fields = {k: field(v) for k, v in per_kind["CPW"].items()}
    for key, definition in fields.items():
        values = [d[key] for d in per_kind.values()]
        if any(v != values[0] for v in values):
            definition.pop("default")
            definition["enum"] = sorted(set(values))
        if key.startswith(("frequency_", "target_frequency_", "mesh_")) or key in {
            "simulation_time_ns", "auto_shutoff", "metal_thickness_um",
            "substrate_relative_permittivity", "substrate_thickness_um"
        }:
            definition["exclusiveMinimum"] = 0
        if key in {"metal_conductivity_s_per_m", "substrate_loss_tangent"}:
            definition["minimum"] = 0
    for key in ("frequency_start_ghz", "frequency_stop_ghz"):
        fields[key].update({"x-unit": "GHz", "x-evidence": {"domain": "rf"}})
    fields["frequency_points"].update(minimum=2, maximum=10001)
    for key in ("pml_layers", "build_cpu_threads"):
        fields[key]["minimum"] = 1
    fields["rf_stack_preset"]["enum"] = sorted(rf.RF_STACK_PRESETS)
    fields["material_stack"].update(items=layer, minItems=1, minContains=1, maxContains=1,
                                    contains={"properties": {"role": {"const": "metal"}}})
    return {**obj(dict(fields, domain={"const": "rf"}, target=TEXT), "domain"),
            "x-defaults-by-kind": per_kind}


def simulation_schemas():
    def bounded(key, typ="number"):
        low, high = settings.LIMITS[key]
        return {"type": typ, "minimum": low, "maximum": high}

    def setting(key):
        typ = "integer" if key in {"frequency_points", "mesh_accuracy"} else "number"
        return {**bounded(key, typ), "default": settings.DEFAULTS[key]}

    layers = array({"$ref": "../common.schema.json#/$defs/layer"})
    row = obj({
        "name": TEXT, "material": {**TEXT, "examples": settings.MATERIAL_CHOICES},
        "thickness_um": bounded("thickness_um"), "etch_depth_um": bounded("etch_depth_um"),
        "sidewall_angle_deg": bounded("sidewall_angle_deg"), "role": {"enum": ["background", "geometry"]},
        "gds_layer": layers["items"], "gds_layers": layers, "slab_gds_layers": layers,
        "slab_extent": {"enum": ["geometry", "full"]}, "conformal": BOOL,
        "mesh_factor": bounded("mesh_factor"), "mesh_order": bounded("mesh_order", "integer"),
    }, "material", "thickness_um", "role")
    presets = settings.STACK_PRESETS
    names = sorted(set(presets) | set(settings.STACK_ALIASES))
    overrides = obj({
        "preset": {"enum": names},
        **{key: {**bounded(field), "x-unit": "um"}
           for key, (_, field) in settings.STACK_OVERRIDES.items()},
    }, "preset")
    stack = {"oneOf": [{"enum": names}, array(row, 1), overrides], "x-presets": presets,
             "examples": [{"preset": "TFLN on SiO2", "box_thickness_um": 4.0}]}
    wavelength = obj({k: setting(k) for k in ("wavelength_start_um", "wavelength_stop_um", "frequency_points")},
                     "wavelength_start_um", "wavelength_stop_um")
    wavelength["properties"]["target_wavelength_um"] = {
        **bounded("wavelength_start_um"), "x-unit": "um",
        "description": "Optional in-band design and reporting wavelength. Defaults to the band midpoint."
    }
    fdtd = obj({
        "domain": {"const": "optical"}, "target": TEXT,
        "propagation_direction": {
            "description": "Signed crystal axis along the device local +X. Must match the cut and resolved layout orientation. This field does not rotate the material tensor.",
            "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"], "x-confirm-default": True,
        },
        **{k: setting(k) for k in ("mesh_accuracy", "simulation_time_fs", "auto_shutoff_min",
                                  "dt_stability_factor", "tfln_temperature_K")},
        **{k: {"enum": v, "default": settings.DEFAULTS[k]} for k, v in settings.OPTIONS.items()},
    }, "domain")
    for name in ("tfln_crystal_cut", "propagation_direction"):
        fdtd["properties"][name].update({
            "x-confirm-default": True,
            "x-evidence": {"domain": "optical", "active_material": "LiNbO3"},
        })
    axis = obj({"parameter": TEXT,
                "values": {**array(NUMBER, 2), "uniqueItems": True,
                           "maxItems": settings.LUMERICAL_SWEEP_MAX_RUNS},
                "start": NUMBER, "stop": NUMBER, "step": {"type": "number", "exclusiveMinimum": 0}},
               "parameter")
    axis["oneOf"] = [
        {"required": ["values"], "maxProperties": 2},
        {"required": ["start", "stop", "step"], "maxProperties": 4},
    ]
    return {"stack": stack, "wavelength": wavelength, "fdtd": fdtd,
            "rf": rf_schema(),
            "sweep": {**array(axis, 1), "x-maxRuns": settings.LUMERICAL_SWEEP_MAX_RUNS}}


def bundle(files):
    """Rebase relative references to local JSON pointers, including common definitions."""
    def key(path):
        return path.replace("/", "__")

    def rewrite(value, source):
        if isinstance(value, list):
            return [rewrite(v, source) for v in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for name, item in value.items():
            if name == "$ref":
                path, _, fragment = item.partition("#")
                target = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
                target = target.removesuffix(".schema.json")
                if target not in files or target == "spec":
                    raise ValueError(f"Unresolved reference: {item}")
                result[name] = f"#/$defs/{key(target)}{fragment}"
            else:
                result[name] = rewrite(item, source)
        return result

    return {**rewrite(files["spec"], "spec"),
            "$defs": {key(p): rewrite(v, p) for p, v in files.items() if p != "spec"}}


def project_schema():
    """Editor output contract, independent of the model's engineering schema."""
    uid = {"type": "integer", "minimum": 1}
    attachment = obj({"own_port": TEXT, "target_port": TEXT, "target_uid": uid},
                     "own_port", "target_port", "target_uid")
    component = obj({
        "uid": uid, "kind": {"enum": sorted(c.DEFAULT_COMPONENT_VALUES)},
        "x": NUMBER, "y": NUMBER, "orientation_deg": NUMBER, "mirrored": BOOL,
        "params": {"type": "object"}, "attachment": {"oneOf": [{"type": "null"}, attachment]},
        "simulation_parent_uid": uid, "auto_placed": BOOL, "spec_id": TEXT,
        "lumerical_export_settings": {"type": "object"},
    }, "uid", "kind", "x", "y", "orientation_deg", "mirrored", "params", "attachment")
    # The editor stores additional per-kind placement and analysis metadata.
    component["additionalProperties"] = True
    fields = {
        "format": {"const": "photonic-layout-native"}, "version": {"const": 1},
        "components": array(component), "next_uid": uid, "next_group_id": uid,
        "next_array_id": uid, "next_module_instance_id": uid,
        "layer_map": {"type": "object", "additionalProperties": TEXT},
    }
    return {"$schema": DRAFT, "title": "Native Max Layout project (project.json)",
            "description": "Resolved editor records. Geometry parameters are checked before conversion.",
            **obj(fields, *fields)}


def generate():
    files = {"common": common()}
    catalog, groups = generate_kinds(files)
    files.update({"simulation/" + k: v for k, v in simulation_schemas().items()})
    spec = obj({
        "spec_version": {"const": VERSION}, "units": {"$ref": "common.schema.json#/$defs/units"},
        "components": array({"oneOf": groups["components"]}, 1),
        "objects": array({"oneOf": groups["objects"]}),
        "stack": ref("simulation/stack"), "wavelength": ref("simulation/wavelength"),
        "simulation": {"oneOf": [ref("simulation/fdtd"), ref("simulation/rf")]},
        "sweep": ref("simulation/sweep"),
        "ring_model": {**obj({
            "group_index": {"type": "number", "exclusiveMinimum": 1, "maximum": 10,
                            "x-evidence": {"domain": "optical"}},
            "loss_db_cm": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000,
                           "x-unit": "dB/cm", "x-evidence": {"domain": "optical"}},
            "resonance_nm": {"type": "number", "exclusiveMinimum": 0, "x-unit": "nm",
                             "x-evidence": {"domain": "optical"}},
        }, "group_index", "loss_db_cm", "resonance_nm"),
            "description": "Calibration for estimating ring Q and FSR from a coupler-only solve. "
                           "Measured or independently simulated values for this waveguide."},
        "budget": obj({"max_runs": {"type": "integer", "minimum": 1, "maximum": 301},
                       "gpu_nodes": {"type": "integer", "minimum": 1, "maximum": 64}}, "max_runs"),
        "assumptions": array(obj({"field": TEXT, "reason": TEXT},
                                 "field", "reason")),
        "unresolved": array(TEXT),
        "report": {**array({"enum": sorted({name for names in settings.REPORTS.values()
                                            for name in names})}, 1), "uniqueItems": True},
        "optimization": obj({"objective": {"enum": ["grating_coupling_efficiency", "mmi_top_output_over_input"]},
                             "center_wavelength_um": {"type": "number", "exclusiveMinimum": 0},
                             "bandwidth_nm": {"type": "number", "minimum": 0},
                             "wavelength_points": {"type": "integer", "minimum": 1, "maximum": 1001},
                             "max_iterations": {"type": "integer", "minimum": 1, "maximum": 10000},
                             "variables": array(obj({"parameter": TEXT, "minimum": NUMBER,
                                                     "maximum": NUMBER},
                                                    "parameter", "minimum", "maximum"), 1)},
                            "objective", "variables", "center_wavelength_um", "bandwidth_nm"),
    }, "spec_version", "components")
    spec["dependentSchemas"] = {
        k: {"required": ["simulation"], "properties": {"simulation": ref("simulation/fdtd")}}
        for k in ("stack", "wavelength", "sweep", "optimization", "ring_model")
    }
    spec["dependentRequired"] = {"report": ["simulation"], "budget": ["sweep"], "ring_model": ["report"]}
    spec["not"] = {"required": ["sweep", "optimization"]}
    files["spec"] = spec
    output = {p + ".schema.json": {"$schema": DRAFT, **v} for p, v in files.items()}
    output["max-layout.bundle.json"] = {"$schema": DRAFT, **bundle(files)}
    output["project.schema.json"] = project_schema()
    output["catalog.json"] = {
        "spec_version": VERSION,
        "description": "Ready indicates built-in setup only. Manual ports require verification. RF uses rf_solver. A null sweep capability requires case-specific validation.",
        "entries": catalog,
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check generated files")
    parser.add_argument("--output", type=Path, default=ROOT / "schema")
    args = parser.parse_args()
    output = generate()
    changed = []
    for name, value in output.items():
        path = args.output / name
        content = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                              allow_nan=False) + "\n").encode()
        if path.is_file() and path.read_bytes() == content:
            continue
        changed.append(name)
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    stale = sorted(str(p.relative_to(args.output)) for p in args.output.rglob("*.schema.json")
                   if str(p.relative_to(args.output)) not in output)
    if stale:
        print("Unexpected schemas:", *stale, sep="\n", file=sys.stderr)
    if args.check and changed:
        print("Missing or outdated:", *changed, sep="\n", file=sys.stderr)
    print(f"{len(output)} files, {len(changed)} differences, {len(stale)} unexpected schemas")
    return int(bool(stale or (args.check and changed)))


if __name__ == "__main__":
    raise SystemExit(main())
