"""Select a workflow only after validating and resolving the entire request."""
import json

from . import optical
from .project import project_payload
from .importer import import_spec
from ..spec_validation import SpecValidator


def resolve_workflow(spec, warnings=None):
    validator = SpecValidator()
    design = import_spec(spec, validator=validator)
    if warnings is not None:
        warnings.extend(design.warnings)
    if "sweep" in spec and "budget" not in spec:
        raise ValueError("sweep requires budget.max_runs including one winning replay")
    workflow = design.simulation["domain"] if design.simulation else "layout"
    for component in design.components:
        kind = component["kind"]
        support = validator.entries[kind]["compiler"][workflow]
        if support != "offline_verified":
            raise ValueError(f"Standalone {workflow} export for {kind} is {support}. "
                             "Use JSON-only mode to save the specification.")
    if workflow == "layout" and design.objects:
        raise ValueError("Simulation objects require a simulation")
    return workflow, design


def _build(spec, warnings, *, project_only):
    workflow, design = resolve_workflow(spec, warnings)
    if workflow == "optical":
        components, settings, inputs = optical.prepare_scene(spec, design)
        payload = optical.checked_payload(components, settings, inputs)
        solved = optical.solver_payload(spec, design, payload)
        if warnings is not None:
            warnings.extend(dict(path="export", message=w) for w in solved["EXPORT_WARNINGS"])
        files = {} if project_only else {"design.py": optical.compile_driver(spec, solved)}
        settings["simulation_time_fs"] = payload["SETTINGS"]["simulation_time_fs"]
        for original, resolved in zip(settings["material_stack"], payload["MATERIAL_STACK"]):
            original["mesh_factor"] = resolved["mesh_factor"]
        project = project_payload(spec, design, components, settings)
        if "sweep" in spec or "optimization" in spec:
            from .jobs import compile_job
            if project_only:
                raise ValueError("Use --output-dir to retain the sweep or optimization notebook")
            files.update(compile_job(spec, design, components, settings, warnings))
    elif workflow == "rf":
        from .rf import prepare_rf, compile_driver
        components, payload = prepare_rf(design)
        if warnings is not None:
            warnings.extend(dict(path="export", message=w) for w in payload["EXPORT_WARNINGS"])
        files = {} if project_only else {"design.py": compile_driver(spec, payload)}
        project = project_payload(spec, design, components, payload["SETTINGS"])
    elif workflow == "layout":
        from .layout import compile_layout
        files = compile_layout(design)
        project = project_payload(spec, design, design.components)
    else:
        raise ValueError(f"No standalone {workflow} adapter")
    return files, project


def native_project(spec, *, warnings=None):
    """Import through the same checks used for an offline compilation."""
    return _build(spec, warnings, project_only=True)[1]


def compile_artifacts(spec, *, warnings=None):
    files, project = _build(spec, warnings, project_only=False)
    files["project.json"] = json.dumps(project, indent=2, allow_nan=False) + "\n"
    return files
