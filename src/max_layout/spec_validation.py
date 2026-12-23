"""Offline validation for engineering specifications."""
from decimal import Decimal, DecimalException
from graphlib import CycleError, TopologicalSorter
import math
import re

from jsonschema import Draft202012Validator

from .runtime import read_schema
from .utils import parse_sequence, inclusive_sweep
from . import constants as c, rf_defaults as rf, simulation_settings as settings


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def check_numbers(value):
    if isinstance(value, (int, float)) and not math.isfinite(value):
        raise ValueError("Numbers must be finite")
    if isinstance(value, (dict, list)):
        for child in value.values() if isinstance(value, dict) else value:
            check_numbers(child)


def sweep_values(axis):
    if "values" in axis:
        return axis["values"]
    start, stop, step = (Decimal(str(axis[k])) for k in ("start", "stop", "step"))
    count = (stop - start) // step + 1
    if not 2 <= count <= settings.LUMERICAL_SWEEP_MAX_RUNS:
        raise ValueError("Expected at least two points within the sweep run limit")
    return [float(start + i * step) for i in range(int(count))]


def check_parameters(kind, params, path, fail):
    for key in ("gap_values", "radius_values"):
        if key in params:
            tokens = re.split(r"[,;\s]+", params[key].strip())
            try:
                values = list(map(float, tokens))
                if any(not math.isfinite(v) or v <= 0 for v in values):
                    raise ValueError
            except ValueError:
                fail(path + "." + key, "Expected a comma-separated list of positive dimensions")
    if kind == "comb_RF_IDE":
        if params["IDE_Offset"] + params["finger_length"] + params["gap"] >= params["length"]:
            fail(path + ".IDE_Offset", "The finger and its clearance must fit inside the conductor")
        if params["finger_width"] > params["signal_width"]:
            fail(path + ".finger_width", "At least one finger must fit in the signal width")
    if kind == "Linear Slab Etch" and params["rib_taper_length"] > params["slab_tip_taper_length"]:
        fail(path + ".rib_taper_length", "Rib taper exceeds the slab tip taper length")
    if kind == "GC-SOI":
        if params["y_span"] >= 2 * params["radius"]:
            fail(path + ".y_span", "Aperture must be smaller than twice the radius")
        if params["etch_depth"] > params["h_total"]:
            fail(path + ".etch_depth", "Etch exceeds the silicon film thickness")
    if not params.get("fill_factors", "").strip():
        return
    try:
        n = math.ceil(params["target_length"] / params["pitch"]) if kind == "GC-SOI" else int(params["N"])
        if n > 100000:
            raise ValueError("Too many teeth to expand the fill sequence safely")
        values = parse_sequence(params["fill_factors"], n)
        if not all(0 < v < 1 for v in values):
            raise ValueError("Tooth fill fractions must be strictly between 0 and 1")
    except (ValueError, OverflowError) as exc:
        fail(path + ".fill_factors", str(exc))


def connection_budget(items, order, schemas, fail, *, scope="Connected"):
    """Bound geometry work before any native port routine runs."""
    remaining = 100_000
    edge_samples = 1_000_000
    for i in order:
        kind = items[i]["kind"]
        p = {**c.DEFAULT_COMPONENT_VALUES[kind], **items[i].get("params", {})}
        fields = schemas[i, "components"]["properties"]["params"]["properties"]
        cost = 100
        for key, value in p.items():
            unit = fields[key].get("x-unit")
            if unit == "um" and abs(value) > 100_000:
                fail(f"components[{i}].params.{key}", f"{scope} dimension exceeds the 100 mm offline limit", "resource_limit")
                return False
            if unit == "count":
                if value > 100_000:
                    fail(f"components[{i}].params.{key}", f"{scope} geometry exceeds the offline sampling budget", "resource_limit")
                    return False
                if kind in c.EDGE_COUPLER_COMPONENT_KINDS and key == "points":
                    edge_samples -= value
                    if edge_samples < 0:
                        fail(f"components[{i}].params.points", "Edge couplers exceed one million total samples", "resource_limit")
                        return False
                else:
                    cost += value
        if kind in {"Tapered CPW", "Symmetric CPW taper"}:
            # One sample per 0.5 µm, independent of the saved point count.
            cost += 2 * p["length"] if kind == "Tapered CPW" else 4 * p["taper_length"]
        if kind == "comb_RF_IDE":
            cost += (p["signal_width"] + p["finger_gap"]) / (p["finger_width"] + p["finger_gap"])
        remaining -= cost
        if remaining < 0:
            fail(f"components[{i}].params", f"{scope} geometry exceeds the offline sampling budget", "resource_limit")
            return False
    return True


def optical_width(item, port):
    """Physical width at known waveguide endpoints, including asymmetric tapers."""
    kind = item["kind"]
    params = {**c.DEFAULT_COMPONENT_VALUES[kind], **item.get("params", {})}
    if kind in {"Straight", "Euler bend", "S-bend"}:
        return params["width"]
    if kind == "Taper":
        return params["width_start" if port == "left" else "width_end"]
    if kind == "SLAB taper":
        return params["initial_width" if port == "left" else "final_width"]
    if kind in {"Grating coupler", "GC-SOI"}:
        return params["wg_width"]
    if kind == "1x2 MMI" and port in settings.AUTOMATIC_PORTS[kind]:
        return params["wg_width"]
    if kind in c.EDGE_COUPLER_COMPONENT_KINDS and port in {"tip", "taper_end", "waveguide_end"}:
        return params.get("top_tip_width" if port == "tip" else "top_end_width")
    return None


def connected_orientations(items, ids, schemas, positions, fail, warnings=None):
    """Resolve parent-first with the same aliases, ports and rotation as the GUI."""
    angles = [item.get("orientation_deg", 0) for item in items]
    parents = {}
    for i, item in enumerate(items):
        if "connect" not in item:
            continue
        parent, _, port = item["connect"]["to"].rpartition(".")
        if not port or parent not in ids:
            fail(f"components[{i}].connect.to", "Expected an existing component id.port")
        else:
            parents[i] = ids[parent]
    if not parents:
        return angles
    try:
        order = list(TopologicalSorter({i: [j] for i, j in parents.items()}).static_order())
    except CycleError as exc:
        cycle = exc.args[1]
        fail(f"components[{cycle[0]}].connect.to",
             "Connection loop: " + " -> ".join(items[i]["id"] for i in cycle))
        return angles
    if not connection_budget(items, order, schemas, fail):
        return angles
    try:
        from .ports import component_global_ports, normalize_port_name, solve_attachment
    except ImportError as exc:
        fail("components", f"Connection checks require NumPy and gdstk ({exc})", "dependency")
        return angles

    ports = {}
    for i in order:
        item = items[i]
        kind = item["kind"]
        params = {**c.DEFAULT_COMPONENT_VALUES[kind], **item.get("params", {})}
        path = f"components[{i}]"
        component = dict(item, params=params, **positions[i], uid=i)
        try:
            if i in parents:
                parent = parents[i]
                link = item["connect"]
                own = normalize_port_name(kind, link["port"])
                remote = normalize_port_name(items[parent]["kind"], link["to"].rpartition(".")[2])
                local = component_global_ports(component).get(own)
                target = ports.get(parent, {}).get(remote)
                if local is None:
                    fail(path + ".connect.port", f"Unknown port {own!r} on {kind}")
                if parent in ports and target is None:
                    fail(path + ".connect.to", f"Unknown target port {remote!r} on {items[parent]['kind']}")
                if local is None or target is None:
                    continue
                # Persisted attachments must satisfy resolve_and_build, even if
                # the GUI also allows a transient alignment snap.
                if local["domain"] != target["domain"]:
                    fail(path + ".connect", f"Incompatible {local['domain']} and {target['domain']} ports")
                    continue
                if warnings is not None and local["domain"] == "optical":
                    width = optical_width(item, own)
                    other = optical_width(items[parent], remote)
                    if width is not None and other is not None and not math.isclose(width, other, abs_tol=1e-9):
                        label = item.get("id", path)
                        warnings.append(dict(path=path + ".connect", code="width_mismatch",
                            message=f"Width mismatch at {label}.{own} ({width:g} µm) and "
                                    f"{link['to']} ({other:g} µm). Check whether a taper is needed."))
                component["attachment"] = {"own_port": own}
                solve_attachment(component, target)
                angles[i] = component["orientation_deg"]
                positions[i] = {"x": component["x"], "y": component["y"]}
            ports[i] = component_global_ports(component)
        except (ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
            fail(path + ".connect", f"Cannot resolve ports for {kind}: {exc}")
    return angles


def unit_warning(warnings, path, name, value, threshold):
    if value >= threshold:
        warnings.append(dict(path=path, code="check_units",
            message=f"Unusually large {name} ({value:g} µm). Check nm versus µm."))


def placement_warnings(spec, index, origin, warnings):
    """Flag gross displacement from the target, without pretending to verify overlap."""
    target = spec["components"][index]
    params = {**c.DEFAULT_COMPONENT_VALUES[target["kind"]], **target.get("params", {})}
    extent = max([100.0] + [abs(v) for k, v in params.items()
                 if isinstance(v, (float, int)) and ("length" in k or "radius" in k or k in {"R_eff", "Lc"})])
    for i, obj in enumerate(spec.get("objects", [])):
        if "position" not in obj or "port" not in obj["kind"].lower():
            continue
        if obj.get("parent") != target.get("id") and ("parent" in obj or len(spec["components"]) > 1):
            continue
        pos = obj["position"]
        distance = math.hypot(pos["x"] - origin["x"], pos["y"] - origin["y"])
        if distance > 3 * extent:
            warnings.append(dict(path=f"objects[{i}].position", code="distant_port",
                message=f"Port is {distance:g} µm from the target origin. Check placement and units."))


def size_warnings(spec, index):
    """Heuristics for review, never solver limits or job approval."""
    warnings = []
    for i, item in enumerate(spec["components"]):
        params = {**c.DEFAULT_COMPONENT_VALUES[item["kind"]], **item.get("params", {})}
        for key, value in item.get("params", {}).items():
            if not isinstance(value, (int, float)):
                continue
            if key in ("pitch", "gc_pitch") and item["kind"] != "Vernier mark":
                unit_warning(warnings, f"components[{i}].params.{key}", "grating pitch", value, 10)
            elif key.split("_")[-1] in {"width", "gap"} or key in {"width_start", "width_end", "etch_depth"}:
                threshold = 100 if item["kind"] in settings.AUTOMATIC_PORTS else 1000
                if key in {"wg_width", "etch_depth", "coupling_gap"} or item["kind"] == "Straight":
                    threshold = 10
                unit_warning(warnings, f"components[{i}].params.{key}", key, value, threshold)
        try:
            settings.check_grating_features(dict(kind=item["kind"], params=params))
        except ValueError as exc:
            warnings.append(dict(path=f"components[{i}].params", code="minimum_feature", message=str(exc)))
        if index != i or "ring_model" in spec:  # Only the coupler is solved.
            continue
        lengths = {k: v for k, v in params.items() if k in {
            "length", "mzi_length", "mzi_total_length", "arm_length", "electrode_length",
            "Lc", "target_length", "feedline_length", "racetrack_length"}}
        if lengths:
            key = max(lengths, key=lengths.get)
            if lengths[key] >= 1000:
                warnings.append(dict(path=f"components[{i}].params.{key}", code="large_simulation",
                    message=f"{key} is {lengths[key]/1000:g} mm. Check the 3D simulation extent and compute cost."))
    return warnings


class SpecValidator:
    def __init__(self, directory=None):
        bundle = read_schema("max-layout.bundle.json", directory)
        catalog = read_schema("catalog.json", directory)
        self.entries = {e["kind"]: e for e in catalog["entries"]}
        self.defs = bundle["$defs"]
        # Dispatch on kind and domain instead of emitting every oneOf branch.
        for group in ("components", "objects"):
            bundle["properties"][group]["items"] = {"type": "object"}
        bundle["properties"]["simulation"] = {
            "type": "object", "required": ["domain"],
            "properties": {"domain": {"enum": ["optical", "rf"]}},
        }
        for dependency in bundle["dependentSchemas"].values():
            dependency["properties"]["simulation"] = {"properties": {"domain": {"const": "optical"}}}
        self.root = Draft202012Validator(bundle)

    def issues(self, spec, *, warnings=None, placements=None):
        if isinstance(spec, dict) and spec.get("format") == "photonic-layout-native":
            return [dict(path="format", code="wrong_format",
                         message="Open project.json in Max Layout. Use engineering design.json for compilation and agent edits.")]
        errors = []

        def fail(path, message, code="invalid"):
            errors.append(dict(path=path, code=code, message=message))

        def check(value, path="", schema=None):
            validator = self.root if schema is None else self.root.evolve(schema=schema)
            for e in validator.iter_errors(value):
                location = path + "".join(f"[{k}]" if isinstance(k, int) else "." + k
                                          for k in e.path)
                message = e.message
                if e.validator == "not" and isinstance(e.validator_value, dict) and "required" in e.validator_value:
                    message = "Choose only one of " + ", ".join(e.validator_value["required"])
                elif e.validator == "not" and e.validator_value == {"const": 0}:
                    message = "Must be nonzero"
                fail(location.lstrip(".") or "$", message)

        try:
            check_numbers(spec)
        except (ValueError, OverflowError, RecursionError) as exc:
            fail("$", str(exc))
            return errors
        check(spec)
        if errors:
            return errors
        ids, components, schemas = set(), {}, {}
        for group in ("components", "objects"):
            for i, item in enumerate(spec.get(group, [])):
                path = f"{group}[{i}]"
                kind = item.get("kind")
                entry = self.entries.get(kind) if isinstance(kind, str) else None
                if not entry or not entry["schema"].startswith(group + "/"):
                    fail(path + ".kind", f"Unknown {group} kind {kind!r}")
                    continue
                schema = self.defs[group + "__" + entry["id"]]
                schemas[i, group] = schema
                check(item, path, schema)
                uid = item.get("id")
                if isinstance(uid, str):
                    if uid in ids:
                        fail(path + ".id", f"Duplicate id {uid!r}")
                    ids.add(uid)
                    if group == "components":
                        components[uid] = i
        sim = spec.get("simulation")
        if sim:
            domain = sim["domain"]
            check(sim, "simulation", self.defs["simulation__" + ("rf" if domain == "rf" else "fdtd")])
        if errors:
            return errors
        for i, item in enumerate(spec.get("objects", [])):
            if "parent" in item and item["parent"] not in components:
                fail(f"objects[{i}].parent", "Unknown parent component")
        for i, item in enumerate(spec["components"]):
            kind = item["kind"]
            path = f"components[{i}].params"
            supplied = item.get("params", {})
            params = {**c.DEFAULT_COMPONENT_VALUES[kind], **supplied}
            check_parameters(kind, params, path, fail)
            if kind in {"Photonic test block", "RF test block"}:
                family = "rf" if kind == "RF test block" else "photonic"
                base = family + "_base_params"
                source = params[family + "_component_kind"]
                params[base] = {**c.DEFAULT_COMPONENT_VALUES[source], **supplied.get(base, {})}
                if family == "photonic" and "primary_sweep_parameter" not in supplied:
                    params["primary_sweep_parameter"] = params["sweep_parameters"][0]
                self.check_block(kind, params, path, check, fail)
        positions = [item.get("position", {"x": 0, "y": 0}) for item in spec["components"]]
        angles = connected_orientations(spec["components"], components, schemas, positions, fail, warnings)
        if placements is not None and not errors:
            placements.extend(dict(position, orientation_deg=angle)
                              for position, angle in zip(positions, angles))
        for i, a in enumerate(spec.get("assumptions", [])):
            fail(f"assumptions[{i}]", a["field"] + " needs external confirmation", "confirmation")
        for i, question in enumerate(spec.get("unresolved", [])):
            fail(f"unresolved[{i}]", question, "confirmation")
        if not sim:
            if warnings is not None:
                warnings.extend(size_warnings(spec, None))
            return errors
        index = components.get(sim["target"]) if "target" in sim else (
            0 if len(spec["components"]) == 1 else None)
        if index is None:
            fail("simulation.target", "Select an existing component id")
            return errors
        target = spec["components"][index]
        kind = target["kind"]
        meta = self.entries[kind]["capabilities"]
        objects = [o for o in spec.get("objects", []) if
                   o.get("parent") == target.get("id") or
                   ("parent" not in o and len(spec["components"]) == 1)]
        if meta["status"] == "unsupported" or bool(meta["rf_solver"]) != (domain == "rf"):
            fail("simulation.target", f"{kind} does not support {domain} simulation", "unsupported")
            return errors
        if warnings is not None:
            warnings.extend(size_warnings(spec, index if domain == "optical" else None))
            placement_warnings(spec, index, positions[index], warnings)
        ring = spec.get("ring_model")
        if ring and kind != "Ring + feedline":
            fail("ring_model", "Available only for Ring + feedline", "unsupported")
        if ring and ("sweep" in spec or "optimization" in spec):
            fail("ring_model", "Not available with a sweep or optimization", "unsupported")
        metrics = settings.REPORTS.get("ring_model" if ring else meta["rf_solver"] or kind, ())
        for j, metric in enumerate(spec.get("report", [])):
            if metric == "fiber_mode_reflection" and target.get("params", {}).get("excitation_type") == "gaussian_beam":
                fail(f"report[{j}]", "Fiber-mode reflection requires fiber-mode excitation", "unsupported")
            elif metric not in metrics or (kind in {"CPW open", "CPW short"} and metric.startswith("S21")):
                hint = (" without ring_model calibration" if metric in settings.REPORTS["ring_model"]
                        and kind == "Ring + feedline" else " with ring_model" if ring else "")
                fail(f"report[{j}]", f"{metric} is unavailable for {kind}{hint}", "unsupported")
        if domain == "rf":
            self.check_rf(kind, sim, objects, fail)
            return errors

        band = spec.get("wavelength")
        if band and band["wavelength_start_um"] >= band["wavelength_stop_um"]:
            fail("wavelength.wavelength_stop_um", "Must exceed the start wavelength")
        elif band and "target_wavelength_um" in band and not (
            band["wavelength_start_um"] <= band["target_wavelength_um"] <= band["wavelength_stop_um"]
        ):
            fail("wavelength.target_wavelength_um", "Target wavelength must lie inside the simulation band")
        if ring and band and not (1000 * band["wavelength_start_um"] < ring["resonance_nm"]
                                  < 1000 * band["wavelength_stop_um"]):
            fail("ring_model.resonance_nm", "Calibrated resonance must lie inside the simulation band")
        try:
            stack = settings.resolve_stack(spec.get("stack", []))
        except ValueError as exc:
            fail("stack", str(exc))
            return errors
        for i, row in enumerate(stack):
            if warnings is not None and "etch_depth_um" in row:
                unit_warning(warnings, f"stack[{i}].etch_depth_um", "etch depth", row["etch_depth_um"], 10)
            if row.get("etch_depth_um", 0) > row["thickness_um"]:
                fail(f"stack[{i}].etch_depth_um", "Etch exceeds film thickness")
        if not any(r["role"] == "geometry" and r["thickness_um"] > 0 for r in stack):
            fail("stack", "Optical simulation requires an active device film")
        if not band:
            fail("wavelength", "Specify a wavelength band for the optical simulation")
        if any(r["material"] == "LiNbO3" and r["thickness_um"] > 0 for r in stack):
            cut = sim.get("tfln_crystal_cut")
            direction = sim.get("propagation_direction")
            if not cut:
                fail("simulation.tfln_crystal_cut", "Confirm the TFLN crystal cut", "confirmation")
            if not direction:
                fail("simulation.propagation_direction", "Confirm the in-plane crystal direction", "confirmation")
            elif cut:
                try:
                    actual = settings.propagation_direction(cut, angles[index])
                    if actual != direction:
                        fail("simulation.propagation_direction",
                             f"{cut}-cut at {angles[index]:g}° gives {actual}, requested {direction}. "
                             "Change the layout rotation or the requested direction.")
                except ValueError as exc:
                    fail("simulation.propagation_direction", str(exc))
        elif "propagation_direction" in sim:
            fail("simulation.propagation_direction", "Crystal direction requires an active LiNbO3 layer")
        if meta["status"] == "needs_ports":
            sources = {"FDTD port", "Fiber-axis FDTD port", "Gaussian source"}
            receivers = sources - {"Gaussian source"} | {"Mode expansion monitor", "Power monitor"}
            inputs = {i for i, o in enumerate(objects) if o["kind"] in sources}
            outputs = {i for i, o in enumerate(objects) if o["kind"] in receivers}
            if not inputs or not outputs or len(inputs | outputs) < 2:
                fail("objects", f"{kind} needs explicit excitation and a receiver", "needs_ports")
        params = {**c.DEFAULT_COMPONENT_VALUES[kind], **target.get("params", {})}
        # JSON permits integral spellings for continuous parameters.
        for key, value in params.items():
            if type(value) is int and c.COMPONENT_SPECS[kind][key][0] == "float":
                params[key] = float(value)
        component = {"kind": kind, "params": params}
        prop = schemas[index, "components"]["properties"]["params"]["properties"]
        for name, definition in prop.items():
            if definition.get("x-confirm-default") and name not in target.get("params", {}):
                fail(f"components[{index}].params.{name}", "Confirm this default", "confirmation")
        if "sweep" in spec:
            axes = []
            eligible = {p["parameter"] for p in settings.sweepable_component_parameters(component)}
            for i, axis in enumerate(spec["sweep"]):
                name = axis["parameter"]
                if name not in eligible:
                    fail(f"sweep[{i}].parameter", f"{name} unavailable or repeated for {kind}")
                    continue
                eligible.remove(name)
                try:
                    values = sweep_values(axis)
                    for j, value in enumerate(values):
                        check(value, f"sweep[{i}].values[{j}]", prop[name])
                    axes.append(dict(parameter=name, values=values))
                except (ValueError, DecimalException) as exc:
                    fail(f"sweep[{i}]", str(exc))
            if axes:
                try:
                    settings.normalize_lumerical_sweep_spec(component, axes)
                except ValueError as exc:
                    fail("sweep", str(exc))
        if "optimization" in spec:
            opt = spec["optimization"]
            eligible = {p["parameter"] for p in settings.adjoint_optimizable_component_parameters(component)}
            for i, axis in enumerate(opt["variables"]):
                name = axis["parameter"]
                if name not in eligible:
                    fail(f"optimization.variables[{i}].parameter", f"{name} unavailable or repeated for {kind}")
                    return errors
                eligible.remove(name)
            try:
                config = settings.normalize_lumerical_optimization_spec(
                    component, opt["variables"], center_wavelength_um=opt["center_wavelength_um"],
                    bandwidth_nm=opt["bandwidth_nm"], wavelength_points=opt.get("wavelength_points", 7),
                    max_iterations=opt.get("max_iterations", 30))
                if opt["objective"] != config["objective"]["kind"]:
                    fail("optimization.objective", f"Expected {config['objective']['kind']} for {kind}")
            except (ValueError, OverflowError) as exc:
                fail("optimization.variables", str(exc))
        return errors

    def check_block(self, kind, params, path, check, fail):
        family = "rf" if kind == "RF test block" else "photonic"
        source = params[family + "_component_kind"]
        base = family + "_base_params"
        schema = self.defs["components__" + self.entries[source]["id"]]["properties"]["params"]
        check_parameters(source, params[base], path + "." + base, fail)
        selected, ranges = params["sweep_parameters"], params["sweep_ranges"]
        if set(selected) != set(ranges):
            fail(path + ".sweep_ranges", "Provide exactly one range for each selected parameter")
            return
        if family == "photonic" and params["primary_sweep_parameter"] not in selected:
            fail(path + ".primary_sweep_parameter", "Select a swept parameter as primary")
        cases = 1
        for key, rule in ranges.items():
            location = path + ".sweep_ranges." + key
            field = schema["properties"].get(key)
            if not field:
                fail(location, f"Unknown parameter for {source}")
                return
            if "values" in rule:
                values = rule["values"]
            else:
                start, stop, step = (rule[k] for k in ("start", "stop", "step"))
                if stop < start or (stop - start) / step >= 500:
                    fail(location, "Expected an increasing range of at most 500 devices")
                    return
                values = inclusive_sweep(start, stop, step)
            cases *= len(values)
            if cases > 500:
                fail(location, "A test block can contain at most 500 devices")
                return
            for j, value in enumerate(values):
                check(value, f"{location}.values[{j}]", field)

    @staticmethod
    def check_rf(kind, sim, objects, fail):
        try:
            cfg = rf.normalize_rf_configuration(kind, sim)
        except ValueError as exc:
            fail("simulation", str(exc))
            return
        if cfg["rf_workflow"] == "fde" or cfg["rf_port_strategy"] in {
            "component_endpoints", "manual_or_component_endpoints"
        }:
            return
        roles = [(o["kind"], o.get("params", {}).get("rf role",
                  c.DEFAULT_COMPONENT_VALUES[o["kind"]]["rf role"]))
                 for o in objects if o["kind"] in {"RF mode port", "RF power monitor"}]
        if roles.count(("RF mode port", "Source")) != 1:
            fail("objects", "RF FDTD needs exactly one source mode port", "needs_ports")
        if kind not in {"CPW open", "CPW short"} and not any(r == "Output" for _, r in roles):
            fail("objects", "RF FDTD needs an output reference plane", "needs_ports")
