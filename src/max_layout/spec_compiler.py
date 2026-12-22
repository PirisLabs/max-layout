"""Compatibility API for standalone Max Layout compilation."""
from .compiler import optical
from .compiler.dispatcher import compile_artifacts, resolve_workflow


def check_compiler_support(spec):
    """Check the full offline build, including generated syntax."""
    compile_artifacts(spec)


def compile_payload(spec, *, warnings=None):
    workflow, design = resolve_workflow(spec, warnings)
    if workflow != "optical":
        raise ValueError("An optical simulation is required for a Lumerical payload")
    return optical.compile_payload(spec, design)


def compile_spec(spec, *, warnings=None):
    """Return standalone Python for callers that only need source."""
    if "sweep" in spec or "optimization" in spec:
        raise ValueError("Use compile_artifacts for sweep or optimization exports")
    outputs = compile_artifacts(spec, warnings=warnings)
    return outputs["design.py"] if "design.py" in outputs else outputs["layout.py"]
