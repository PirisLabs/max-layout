"""Select a workflow only after validating and resolving the entire request."""
from . import optical
from .capabilities import TFLN
from .importer import import_spec
from ..spec_validation import SpecValidator


def resolve_workflow(spec, warnings=None):
    validator = SpecValidator()
    design = import_spec(spec, validator=validator)
    if warnings is not None:
        warnings.extend(design.warnings)
    for key in ("sweep", "optimization", "objects"):
        if key in spec:
            raise ValueError(f"{key} is unsupported by the standalone compiler")
    workflow = design.simulation["domain"] if design.simulation else "layout"
    for component in design.components:
        kind = component["kind"]
        support = validator.entries[kind]["compiler"][workflow]
        if support != "offline_verified":
            raise ValueError(f"Standalone {workflow} export for {kind} is {support}. "
                             "Use JSON-only mode to save the specification.")
    if workflow == "optical":
        if len(design.components) != 1:
            raise ValueError("Standalone optical export requires a single component")
        stack = spec["stack"]
        preset = stack.get("preset") if isinstance(stack, dict) else stack
        if preset != TFLN:
            raise ValueError(f"Only the {TFLN} preset and its overrides are supported")
    return workflow, design


def compile_artifacts(spec, *, warnings=None):
    workflow, design = resolve_workflow(spec, warnings)
    if workflow == "optical":
        payload = optical.compile_payload(spec, design)
        return {"design.py": optical.compile_driver(spec, payload, warnings=warnings)}
    if workflow == "layout":
        from .layout import compile_layout
        return compile_layout(design)
    raise ValueError(f"No standalone {workflow} adapter")
