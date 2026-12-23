"""Compile bounded experiments without contacting any solver or remote launcher."""
from copy import deepcopy
from hashlib import sha256
import json

from .. import lumerical as lum
from ..simulation_settings import normalize_lumerical_sweep_spec, normalize_lumerical_optimization_spec
from ..spec_validation import sweep_values
from . import optical


def _sweep(spec, design, nominal, settings):
    parent = design.components[0]
    axes = [dict(parameter=a["parameter"], values=sweep_values(a)) for a in spec["sweep"]]
    plan = normalize_lumerical_sweep_spec(parent, axes)
    budget = spec["budget"]
    nodes = budget.get("gpu_nodes", 1)
    count = plan["point_count"]
    if count + 1 > budget["max_runs"]:
        raise ValueError(f"sweep needs {count} cases plus one winner replay, exceeding budget.max_runs")
    if nodes > count:
        raise ValueError("More GPU nodes than sweep configurations")
    cases = []
    vertices = 0
    for values in lum.expand_lumerical_sweep_points(plan):
        variant = deepcopy(design)
        lum.apply_lumerical_sweep_values(variant.components[0], values)
        components, cfg, inputs = optical.prepare_scene(spec, variant)
        payload = optical.checked_payload(components, cfg, inputs)
        vertices += sum(len(g["vertices_um"]) for g in payload["GEOMETRY"])
        if vertices > 3000000:
            raise ValueError("Sweep exceeds offline polygon budget")
        cases.append(dict(values=values, components=components))
    exporter = lum.generate_lumerical_sweep_notebook
    if nodes > 1:
        settings["lumerical_multigpu"] = dict(node_count=nodes, simulations_per_gpu=1)
        exporter = lum.generate_lumerical_multigpu_sweep_notebook
    notebook, notices = exporter(cases, settings, plan, nominal_components=nominal)
    return notebook, notices, dict(kind="sweep", configurations=count, winner_replay=1,
                                   solves=count+1, gpu_nodes=nodes, max_runs=budget["max_runs"],
                                   axes={a["parameter"]: a["values"] for a in axes})


def _adjoint(spec, design, nominal, settings):
    from ..lumerical_optimization import generate_lumerical_adjoint_notebook
    opt = spec["optimization"]
    if "max_iterations" not in opt:
        raise ValueError("optimization needs an explicit max_iterations budget")
    plan = normalize_lumerical_optimization_spec(
        design.components[0], opt["variables"], center_wavelength_um=opt["center_wavelength_um"],
        bandwidth_nm=opt["bandwidth_nm"], wavelength_points=opt.get("wavelength_points", 7),
        max_iterations=opt["max_iterations"])
    objective = plan["objective"]
    if (objective["wavelength_start_um"] < settings["wavelength_start_um"] - 1e-9 or
            objective["wavelength_stop_um"] > settings["wavelength_stop_um"] + 1e-9):
        raise ValueError("Optimization objective must lie within the requested wavelength band")
    notebook, notices = generate_lumerical_adjoint_notebook(nominal, settings, plan)
    return notebook, notices, dict(kind="adjoint", objective=objective["kind"], gpu_nodes=1,
                                   max_iterations=opt["max_iterations"], solves=None,
                                   alignment_iterations=plan["optimizer"]["alignment_max_iterations"]
                                   if plan["alignment_parameters"] else 0)


def compile_job(spec, design, components, settings, warnings):
    if len(design.components) != 1 or design.objects or design.components[0]["kind"] not in {
            "Grating coupler", "GC-SOI", "1x2 MMI"}:
        raise ValueError("Experiments require one automatic grating or 1x2 MMI")
    exporter = _sweep if "sweep" in spec else _adjoint
    notebook, notices, work = exporter(spec, design, components, dict(settings, run_after_build=True))
    cost = lum.simulation_payload(components, settings)["SETTINGS"]["optical_cost"]
    work["gpu_hours_per_solve_at_time_limit"] = cost["gpu_hours_at_time_limit"]
    work["nominal_reports"] = spec.get("report", [])
    work["spec_sha256"] = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if warnings is not None:
        warnings.append(dict(path="experiment", message=json.dumps(work)))
        warnings.extend(dict(path="experiment", message=w) for w in dict.fromkeys(notices)
                        if not w.startswith("Layout origin moved"))
    # Approval belongs to the operator of the exported notebook, never to the model.
    token = "approve " + work["spec_sha256"][:12]
    gate = (f"_approved_job = None\nprint({json.dumps(work)!r})\n"
            f"if input('Licensed GPU execution. Type {token} to continue: ') != {token!r}:\n"
            "    raise RuntimeError('Execution declined')\n"
            f"_approved_job = {token!r}\n")
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if gate:
            source = gate + source
            gate = ""
        elif "release" not in source[:150].lower():
            source = (f"if globals().get('_approved_job') != {token!r}:\n"
                      "    raise RuntimeError('Approve the workload in the first cell')\n" + source)
        if "SWEEP_CASES = _sweep_json.loads" in source:
            source += (f"\nif len(SWEEP_CASES) + 1 > {work['max_runs']}:\n"
                       "    raise RuntimeError('Sweep exceeds the reviewed run budget')\n")
        cell["source"] = source.splitlines(True)
        compile(source, "experiment.ipynb", "exec")
    return {"workload.json": json.dumps(work, indent=2) + "\n",
            "experiment.ipynb": json.dumps(notebook, allow_nan=False) + "\n"}
