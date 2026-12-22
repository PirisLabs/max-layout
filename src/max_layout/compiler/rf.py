"""Local MODE and FDTD drivers from the same RF payload and runtime as notebooks."""
import pprint
import textwrap

from . import measurements
from .. import lumerical_rf as rf


def prepare_rf(design):
    if len(design.components) != 1:
        raise ValueError("Select a single RF target")
    parent, = design.components
    sim = design.simulation
    if sim.get("run_after_build"):
        raise ValueError("Solving requires the local --run option")
    for key in ("frequency_start_ghz", "frequency_stop_ghz"):
        if key not in sim:
            raise ValueError(f"Standalone rf export needs {key}")
    components = design.components + design.objects
    if any(o["kind"] not in rf.RF_SIMULATION_ONLY_KINDS for o in design.objects):
        raise ValueError("RF export only accepts RF mode ports and power monitors")
    cfg = {k: v for k, v in sim.items() if k not in {"domain", "target"}}
    cfg.update(primary_component_uid=parent["uid"], scope_uids=[c["uid"] for c in components],
               run_after_build=False)
    payload, _ = rf.rf_payload(components, cfg)
    settings = payload["SETTINGS"]
    if settings["rf_workflow"] == "fde":
        if design.objects:
            raise ValueError("MODE cross sections cannot use RF planes")
    else:
        if design.objects and settings["rf_port_strategy"] == "component_endpoints":
            raise ValueError("Choose manual planes or component_endpoints")
        planes = payload["RF_MODE_PORTS"] + payload["RF_POWER_MONITORS"]
        roles = [rf._role(p["rf_role"]) for p in planes]
        x0, y0, x1, y1 = payload["BOUNDING_BOX_UM"]
        for plane in planes:
            x, y = plane["center_um"]
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                raise ValueError(f'RF plane {plane["name"]} is outside the device')
        if parent["kind"] in rf.RF_ONE_PORT_KINDS and "output" in roles:
            raise ValueError("One-port devices cannot use an output reference")
        if len(set(p["name"] for p in planes)) != len(planes):
            raise ValueError("RF plane names must be unique")
        if sum(rf._role(p["rf_role"]) == "source" for p in payload["RF_MODE_PORTS"]) != 1:
            raise ValueError("RF FDTD requires exactly one source")
        if parent["kind"] not in rf.RF_ONE_PORT_KINDS and "output" not in roles:
            raise ValueError("RF FDTD needs an output plane")
    return components, payload


_START = """
if __name__ == "__main__":
    import argparse
    import tempfile
    from pathlib import Path
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="Solve with the configured RF resource")
    SETTINGS["run_after_build"] = parser.parse_args().run
    REMOTE_WORK = tempfile.mkdtemp(prefix="design-", dir=str(Path.cwd()))
    print("Output directory", REMOTE_WORK, flush=True)
    try:
"""
_SAVE = """
fdtd.save(REMOTE_INSPECTION_PROJECT)
if not Path(REMOTE_INSPECTION_PROJECT).stat().st_size:
    raise RuntimeError("Empty inspection project")
print("Inspection project", REMOTE_INSPECTION_PROJECT)
if INPUT_SPEC.get("report") and not SETTINGS["run_after_build"]:
    print("Reports deferred until --run", INPUT_SPEC["report"])
if SETTINGS["run_after_build"]:
"""
_CLOSE = """
    finally:
        if globals().get("fdtd") is not None:
            fdtd.close()
"""


def compile_driver(spec, payload):
    fde = payload["SETTINGS"]["rf_workflow"] == "fde"
    builder = rf._RF_FDE_BUILD_REMOTE if fde else rf._RF_FDTD_BUILD_REMOTE
    solve = rf._RF_FDE_RUN_REMOTE if fde else rf._RF_FDTD_RUN_REMOTE
    source = "".join(f"{k} = {pprint.pformat(v, sort_dicts=False)}\n"
                     for k, v in {"INPUT_SPEC": spec, **payload}.items())
    run = solve + "\n" + rf._RF_SAVE_RESULTS_REMOTE + measurements.RF + measurements.FINALIZE
    source += _START + textwrap.indent(measurements.START + builder + _SAVE + textwrap.indent(run, "    "), "        ") + _CLOSE
    compile(source, "design.py", "exec")
    return source
