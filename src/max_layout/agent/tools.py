"""Read-only discovery and revision-bound engineering checks."""
from copy import deepcopy
import json

from ..rf_defaults import rf_workflow_for_component
from ..runtime import read_schema
from ..compiler.topology import EXPLICIT, ROUTES

from ..lumerical import MAX_OPTICAL_GPU_HOURS
from ..model_context import context
from ..simulation_settings import REPORTS, STACK_PRESETS
from ..spec_compiler import compile_artifacts, compile_payload
from ..spec_validation import SpecValidator
from .registry import Registry

TEXT = {"type": "string", "minLength": 1, "maxLength": 200}
REF = {"revision": {"type": "integer", "minimum": 1}}


def list_components(search=""):
    return {name: item for name, item in context().items()
            if search.casefold() in (name + " " + item["description"]).casefold()}


def get_component_schema(kind):
    result = context([kind])
    if kind == "Ring + feedline":
        result = deepcopy(result)
        result["parameters"][kind]["Lc"]["description"] = (
            "Straight section length of the bus waveguide alongside the ring (µm). "
            "The ring stays circular. Its radius is ring_radius. Keep the feedline "
            "default when defaults are authorized and no bus length was specified."
        )
    return result


def list_material_stacks():
    return sorted(STACK_PRESETS)


def get_material_stack(preset):
    return context(stack=preset)


def get_simulation_schema(domain, kind=None):
    if domain == "rf":
        if not kind:
            raise ValueError("Specify the RF component kind")
        result = context(rf_kind=kind)
        result["rf"]["run_after_build"] = False
        result["reports"] = [m for m in REPORTS[rf_workflow_for_component(kind)]
                             if not (kind in {"CPW open", "CPW short"} and m.startswith("S21"))]
        return result
    result = context(sections=("fdtd", "wavelength", "sweep"))
    result["reports"] = REPORTS.get(kind, ()) if kind else {
        key: names for key, names in REPORTS.items() if key not in {"fde", "fdtd", "ring_model"}}
    if kind in (None, "Ring + feedline"):
        result["ring_model_reports"] = REPORTS["ring_model"]
    fields = read_schema("spec.schema.json")["properties"]
    result.update(optimization=fields["optimization"], budget=fields["budget"],
                  ring_model=fields["ring_model"])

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
            "ring_model": {"group_index": "number", "loss_db_cm": "number", "resonance_nm": "in-band number"},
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
                "Automatic devices, connected Straight/Taper/S-bend/Euler bend routes or explicit endpoint pairs. "
                "GC-SOI requires SOI grating coupler (Ansys), Linear Slab Etch requires "
                "Linear Slab Etch TFLN, others use TFLN on SiO2. 1x2 MMI also accepts "
                "TFLN MMI (3 um SiO2). Explicit FDTD ports replace automatic ports on routes, ring with feedline and edge couplers. Set objects[].parent, port and params.order (source 1)."
            ),
            "ring": "For Q or FSR supply ring_model with user-calibrated values and explicit bus ports. Solves only the coupler and reports the ring_model_reports. A full ring has no loss and cannot give Q.",
            "cost": f"Reports, sweeps and optimization are refused above {MAX_OPTICAL_GPU_HOURS} estimated GPU-hours per solve, such as both MZI modulators and full rings.",
            "rf": "One RF component with explicit frequency_start_ghz and frequency_stop_ghz. CPW uses FDE. For FDTD supply manual RF planes or rf_port_strategy=component_endpoints. Omit run_after_build.",
            "experiments": "Automatic grating or 1x2 MMI. Specify sweep plus budget.max_runs including one replay and optional budget.gpu_nodes, or optimization with max_iterations. Creates experiment.ipynb and workload.json alongside nominal files. Reports apply to nominal design.py.",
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
        result = {key: deepcopy(entry[key]) for key in ("kind", "capabilities", "compiler")}
        result["endpoints"] = EXPLICIT.get(kind, entry["capabilities"]["optical_ports"])
        result["connected_routes"] = kind in ROUTES
        result["reports"] = (get_simulation_schema("rf", kind)["reports"] if entry["capabilities"]["rf_solver"]
                             else REPORTS.get(kind, ()))
        if kind == "Ring + feedline":
            result["ring_model_reports"] = REPORTS["ring_model"]
        result["experiment_notebook"] = kind in {"Grating coupler", "GC-SOI", "1x2 MMI"}
        return result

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
        project = json.loads(self.artifacts["project.json"])
        self.preview = dict(objects=len(project["components"]), domain=self.spec.get("simulation", {}).get("domain", "layout"))
        if "workload.json" in self.artifacts:
            self.preview["workload"] = json.loads(self.artifacts["workload.json"])
        if self.preview["domain"] == "optical":
            cost = compile_payload(self.spec)["SETTINGS"].get("optical_cost")
            if cost:
                self.preview["cost_estimate"] = cost
            if "ring_model" in self.spec:
                self.preview["model"] = "coupler only, with calibrated ring estimate"
        if self.preview["domain"] == "rf":
            cfg = project["components"][0]["lumerical_rf_export_settings"]
            self.preview.update(solver=cfg["rf_workflow"], resource=cfg["resource_mode"],
                                frequency_points=cfg["frequency_points"], strategy=cfg["rf_port_strategy"])
        return dict(supported=True, revision=revision, outputs=list(self.artifacts), preview=self.preview)
