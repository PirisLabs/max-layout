"""Read compact context from generated schemas in the checkout or zipapp."""
from .runtime import read_schema
from .parameter_metadata import visible_catalog
from .simulation_settings import STACK_ALIASES, STACK_OVERRIDES


def context(kinds=(), *, stack=None, rf_kind=None, sections=(), directory=None):
    def read(name):
        return read_schema(name, directory)

    if not any((kinds, stack, rf_kind, sections)):
        # Ports and monitors are building blocks for a simulation, not targets.
        entries = {e["kind"]: e for e in read("catalog.json")["entries"]}
        return {kind: {
            "description": description,
            "simulation": "setup_object" if entries[kind]["category"] == "simulation"
                          else entries[kind]["capabilities"]["status"],
        } for kind, description in visible_catalog().items()}
    if rf_kind and (stack or sections):
        raise ValueError("Select RF or optical simulation settings for one request")
    result = {}
    if kinds:
        paths = {e["kind"]: e["schema"] for e in read("catalog.json")["entries"] if e["visible"]}
        result["parameters"] = {}
        for kind in kinds:
            if kind not in paths:
                raise ValueError(f"Unknown or hidden component {kind}")
            result["parameters"][kind] = read(paths[kind])["properties"]["params"]["properties"]
    if stack:
        schema = read("simulation/stack.schema.json")
        key = STACK_ALIASES.get(stack, stack)
        if key not in schema["x-presets"]:
            raise ValueError(f"Unknown stack preset {stack}")
        rows = schema["x-presets"][key]
        override_fields = schema["oneOf"][2]["properties"]
        result["stack"] = {
            "preset": stack,
            "layers": rows,
            "overrides": {k: override_fields[k] for k, (names, _) in STACK_OVERRIDES.items()
                          if any(row["name"] in names for row in rows)},
        }
    if rf_kind:
        rf = read("simulation/rf.schema.json")
        if rf_kind not in rf["x-defaults-by-kind"]:
            raise ValueError(f"No RF solver for {rf_kind}")
        result["rf_requirements"] = {key: field["x-evidence"] for key, field in rf["properties"].items()
                                     if "x-evidence" in field}
        result["rf"] = {"domain": "rf", **rf["x-defaults-by-kind"][rf_kind]}
    for section in sections:
        if section not in ("fdtd", "wavelength", "sweep"):
            raise ValueError(f"Unsupported section {section}")
        result[section] = read(f"simulation/{section}.schema.json")
    return result
