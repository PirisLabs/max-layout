"""Read-only discovery and revision-bound engineering checks."""
from copy import deepcopy

from ..model_context import context
from ..simulation_settings import REPORTS, STACK_PRESETS
from ..spec_compiler import compile_artifacts
from ..spec_validation import SpecValidator
from .registry import Registry

TEXT = {"type": "string", "minLength": 1, "maxLength": 200}
REF = {"revision": {"type": "integer", "minimum": 1}}


def list_components(search=""):
    return {name: item for name, item in context().items()
            if search.casefold() in (name + " " + item["description"]).casefold()}


def get_component_schema(kind):
    return context([kind])


def list_material_stacks():
    return sorted(STACK_PRESETS)


def get_material_stack(preset):
    return context(stack=preset)


def get_simulation_schema(domain, kind=None):
    if domain == "rf":
        if not kind:
            raise ValueError("Specify the RF component kind")
        return context(rf_kind=kind)
    result = context(sections=("fdtd", "wavelength", "sweep"))
    result["reports"] = REPORTS.get(kind, ()) if kind else {
        key: names for key, names in REPORTS.items() if key in {"Grating coupler", "GC-SOI", "1x2 MMI"}}

    return result


def get_spec_format():
    return {
        "required": {"spec_version": 1, "components": [{"kind": "exact component name",
                     "id": "unique string", "params": {}}]},
        "optional": {
            "units": "um", "stack": {"preset": "exact name"},
            "simulation": {"domain": "optical or rf", "target": "component id"},
            "wavelength": {"wavelength_start_um": "number", "wavelength_stop_um": "number", "target_wavelength_um": "optional in-band target"},
            "report": ["supported metric names"], "objects": "array of kind, params and parent",
            "sweep": "array of sweep axes", "optimization": "optimization settings",
        },
        "instructions": [
            "For no rotation, omit orientation_deg. Never create a placement object.",
            "Optional orientation_deg, mirrored and either position {x,y} or connect {port,to} go directly in components[i].",
            "Put layer overrides directly beside preset in stack. No overrides wrapper.",
            "Grating reports must use the exact names below. Fiber reflection is a power fraction.",
        ],
        "grating_reports": REPORTS["Grating coupler"],
        "compiler": {
            "layout": "One or more components without simulation or objects. Outputs project.json, layout.py, layout.gds and manifest.json.",
            "optical": (
                "One optical offline_verified component with automatic ports. "
                "GC-SOI requires SOI grating coupler (Ansys), Linear Slab Etch requires "
                "Linear Slab Etch TFLN, others use TFLN on SiO2. 1x2 MMI also accepts "
                "TFLN MMI (3 um SiO2). No manual objects, sweeps or optimization."
            ),
            "rf": "JSON only. Do not downgrade a simulation request to layout.",
        },
    }


class Design:
    def __init__(self):
        self.validator = SpecValidator()
        self.audit = None
        self.summary = []
        self.artifacts = {}
        self.revision = 0
        self.spec = None
        self.valid = self.supported = False
        self.warnings = []
        self.registry = Registry()
        add = self.registry.register
        add(self.get_component_capabilities, "Compare GUI capabilities with standalone export support. "
            "Offline verification still requires a check of the complete design.", {"kind": TEXT}, ["kind"])
        add(list_components, "Find visible components and simulation objects by optional substring.", {"search": TEXT})
        add(get_component_schema, "Get exact parameter names, constraints and units.", {"kind": TEXT}, ["kind"])
        add(list_material_stacks, "List available stack presets.")
        add(get_material_stack, "Get preset layers and permitted overrides.", {"preset": TEXT}, ["preset"])
        add(get_simulation_schema, "Optical settings and reports or RF defaults. Supply kind for reports and RF.",
            {"domain": {"enum": ["optical", "rf"]}, "kind": TEXT}, ["domain"])
        add(get_spec_format, "Discover the specification structure and compiler scope.")
        add(self.validate_spec, "Replace the draft with a complete spec. Return revision, errors and warnings.",
            {"spec": {"type": "object"}, "quotes": {
                "type": "object", "maxProperties": 150,
                "description": "Map each field path to the exact human phrase naming that value, including units.",
                "additionalProperties": {"type": "string", "minLength": 1, "maxLength": 500}}}, ["spec"])
        add(self.check_compiler_support, "Check if a validated revision can be compiled offline.", REF, REF)

    def get_component_capabilities(self, kind):
        entry = self.validator.entries.get(kind)
        if not entry or not entry["visible"]:
            raise ValueError(f"Unknown or hidden component {kind}")
        return {key: deepcopy(entry[key]) for key in ("kind", "capabilities", "compiler")}

    def validate_spec(self, spec, quotes=None):
        self.revision += 1
        self.valid = self.supported = False
        self.artifacts = {}
        self.summary = []
        self.spec = deepcopy(spec)
        self.warnings = []
        issues = self.validator.issues(self.spec, warnings=self.warnings)
        if not issues and self.audit:
            self.summary, conflicts, notices = self.audit(self.spec, quotes or {})
            self.warnings.extend(notices)
            issues.extend(conflicts)
        self.valid = not issues
        return dict(revision=self.revision, valid=self.valid, issues=issues[:12],
                    requires_input=bool(issues) and all(
                        i["code"] == "confirmation" or
                        (i["path"] in {"stack", "wavelength"} and i["path"] not in spec)
                        for i in issues),
                    warnings=[w for w in self.warnings if w["code"] != "verify_value"][:12])

    def require_valid(self, revision):
        if revision != self.revision or not self.valid:
            raise ValueError("Validate the current draft first. Stale or invalid revision.")

    def check_compiler_support(self, revision):
        self.require_valid(revision)
        self.supported = False
        self.artifacts = {}
        try:
            self.export_warnings = []
            self.artifacts = compile_artifacts(self.spec, warnings=self.export_warnings)
            self.compiled_spec = deepcopy(self.spec)
        except (ValueError, ArithmeticError, RuntimeError, SyntaxError, OSError) as exc:
            return dict(supported=False, reason=str(exc))
        self.supported = True
        return dict(supported=True, revision=revision, outputs=list(self.artifacts))
