"""Read-only discovery and revision-bound engineering checks."""
from copy import deepcopy

from ..model_context import context
from ..simulation_settings import REPORTS, STACK_PRESETS
from ..spec_compiler import check_compiler_support as preflight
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
    result["reports"] = REPORTS.get(kind, ())
    return result


def get_spec_format():
    return {
        "required": {"spec_version": 1, "components": [{"kind": "exact component name",
                     "id": "unique string", "params": {}}]},
        "optional": {
            "units": "um", "stack": {"preset": "exact name", "overrides": "put fields directly beside preset"},
            "simulation": {"domain": "optical or rf", "target": "component id"},
            "wavelength": {"wavelength_start_um": "number", "wavelength_stop_um": "number"},
            "report": ["supported metric names"], "objects": "array of kind, params and parent",
            "sweep": "array of sweep axes", "optimization": "optimization settings",
        },
        "placement": "Optional orientation_deg, mirrored and either position {x,y} or connect {port,to}.",
        "compiler": "One optical Grating coupler on TFLN on SiO2, automatic ports, no objects, sweeps or optimization.",
    }


class Design:
    def __init__(self):
        self.validator = SpecValidator()
        self.revision = 0
        self.spec = None
        self.valid = self.supported = False
        self.warnings = []
        self.registry = Registry()
        add = self.registry.register
        add(list_components, "Find visible components and simulation objects by optional substring.", {"search": TEXT})
        add(get_component_schema, "Get exact parameter names, constraints and units.", {"kind": TEXT}, ["kind"])
        add(list_material_stacks, "List available stack presets.")
        add(get_material_stack, "Get preset layers and permitted overrides.", {"preset": TEXT}, ["preset"])
        add(get_simulation_schema, "Optical settings and reports or RF defaults. Supply kind for reports and RF.",
            {"domain": {"enum": ["optical", "rf"]}, "kind": TEXT}, ["domain"])
        add(get_spec_format, "Discover the specification structure and compiler scope.")
        add(self.validate_spec, "Replace the draft with a complete spec. Return revision, errors and warnings.",
            {"spec": {"type": "object"}}, ["spec"])
        add(self.check_compiler_support, "Check if a validated revision can be compiled offline.", REF, REF)

    def validate_spec(self, spec):
        self.revision += 1
        self.valid = self.supported = False
        self.spec = deepcopy(spec)
        self.warnings = []
        issues = self.validator.issues(self.spec, warnings=self.warnings)
        self.valid = not issues
        return dict(revision=self.revision, valid=self.valid, issues=issues[:12], warnings=self.warnings[:12])

    def require_valid(self, revision):
        if revision != self.revision or not self.valid:
            raise ValueError("Validate the current draft first. Stale or invalid revision.")

    def check_compiler_support(self, revision):
        self.require_valid(revision)
        try:
            preflight(self.spec)
        except ValueError as exc:
            return dict(supported=False, reason=str(exc))
        self.supported = True
        return dict(supported=True, revision=revision)
