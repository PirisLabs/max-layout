"""Single-bus coupled-ring estimate from a local bus/arc solve and calibration."""
import math

import numpy as np

from .importer import import_spec
from .optical import compile_payload, compile_driver


def coupler_payload(spec, group_index, loss_db_cm, resonance_nm):
    if any(key in spec for key in ("optimization", "sweep", "report")):
        raise ValueError("Use a single ring without full-device report requests")
    design = import_spec(spec)
    component, = design.components
    p = component["params"]
    if (component["kind"] != "Ring + feedline" or p["resonator_count"] != 1
            or p["add_grating_couplers"] or component["orientation_deg"] or component["mirrored"]
            or p["resonator_layer"] != p["layer"] or len(design.objects) != 2):
        raise ValueError("Use one unrotated, single-layer ring with two bus ports and no gratings")
    payload = compile_payload(spec, design)
    cfg = payload["SETTINGS"]
    if set(spec["simulation"]) - {"domain", "target", "tfln_crystal_cut", "propagation_direction",
                                  "simulation_time_fs", "mesh_accuracy", "auto_shutoff_min",
                                  "pml_profile", "resource_mode", "dt_stability_factor"}:
        raise ValueError("Use the basic optical simulation settings for a reduced ring")
    if not (0 < group_index < 100 and 0 < loss_db_cm < 10000 and
            1000*cfg["wavelength_start_um"] < resonance_nm < 1000*cfg["wavelength_stop_um"]):
        raise ValueError("Supply a positive calibrated group index, loss and in-band resonance")
    radius, width, bus = p["ring_radius"], p["ring_width"], p["wg_width"]
    gap = p["coupling_gap"]
    # Retain the local arc up to 5 um extra separation. Continue it beyond
    # both x boundaries so there are no reflecting ends inside the box.
    if radius < 50 or width >= 5 or bus >= 5:
        raise ValueError("The local arc model needs radius >= 50 µm and widths below 5 µm")
    half = math.sqrt(10*radius - 25)
    padding = max(cfg["domain_padding_um"][key] for key in ("x_min", "x_max"))
    outer = half + padding + max(2, cfg["pml_geometry_overlap_um"])
    if outer >= radius - width/2 or 2*outer > p["Lc"]:
        raise ValueError("The coupling straight or radius cannot accommodate the arc and PML")
    x = np.linspace(-outer, outer, 1001)
    side = 1 if p["resonator_side"].lower() == "upper" else -1
    def arc(r):
        y = side * (bus/2 + gap + width/2 + radius - np.sqrt(r*r - x*x))
        return np.column_stack((x, y))
    curve = np.vstack((arc(radius-width/2), arc(radius+width/2)[::-1]))
    ref = dict(component_uid=component["uid"], component_kind=component["kind"],
               layer=p["layer"], datatype=p["datatype"])
    payload["GEOMETRY"] = [
        dict(ref, name="bus", vertices_um=[[-outer,-bus/2],[outer,-bus/2],[outer,bus/2],[-outer,bus/2]]),
        dict(ref, name="open_arc", vertices_um=curve.tolist())]
    payload["BOUNDING_BOX_UM"] = [-half, min(-bus/2, float(curve[:,1].min())),
                                  half, max(bus/2, float(curve[:,1].max()))]
    for port in payload["PORTS"]:
        port.pop("boundary_leads", None)
        port["center"] = [half if port["outward_orientation_deg"] == 0 else -half, 0.]
    cfg["simulation_time_fs"] = max(10000, math.ceil(4*outer*group_index/0.299792458 + 2000),
                                    spec["simulation"].get("simulation_time_fs", 0))
    cfg["ring_model"] = dict(group_index=group_index, loss_db_cm=loss_db_cm,
                             resonance_nm=resonance_nm, perimeter_um=2*math.pi*radius)
    payload["EXPORT_WARNINGS"] = ["Reduced coupler only. Assumes a reciprocal lossless coupler, "
                                  "constant group index and calibrated round-trip loss and phase."]
    return payload


def compile_model(spec, group_index, loss_db_cm, resonance_nm):
    payload = coupler_payload(spec, group_index, loss_db_cm, resonance_nm)
    return compile_driver(dict(spec, report=["transmission"]), payload)


MODEL = """
def estimate_ring(wavelength, through, calibration):
    # All-pass response with a phase anchor. No absolute resonance prediction.
    if (len(wavelength) < 3 or np.any(np.diff(wavelength) <= 0)
            or not np.all(np.isfinite(through)) or np.any((through <= 0) | (through > 1))):
        raise ValueError("Invalid passive through spectrum for the lossless coupler model")
    length = calibration["perimeter_um"]
    optical_length_nm = 1000 * calibration["group_index"] * length
    anchor = calibration["resonance_nm"]
    if not wavelength[0] < anchor < wavelength[-1]:
        raise ValueError("Calibration resonance outside measured band")
    attenuation = 10 ** (-calibration["loss_db_cm"] * length / 200000)
    t0 = np.sqrt(np.interp(anchor, wavelength, through))
    product = t0 * attenuation
    if not 0 < product < 1 or t0 >= 1:
        raise ValueError("Unresolved coupling or round-trip loss")
    ratio = (1-product)/(2*np.sqrt(product))
    if not 0 < ratio < 1:
        raise ValueError("No resolved high-finesse resonance")
    fsr = anchor**2 / optical_length_nm
    linewidth = 2 * fsr * np.arcsin(ratio) / np.pi
    # Sample the calibrated dip finely even when the requested band is wide.
    grid = np.unique(np.r_[np.linspace(wavelength[0], wavelength[-1], 20001),
                           anchor + linewidth * np.linspace(-10, 10, 1001)])
    grid = grid[(grid >= wavelength[0]) & (grid <= wavelength[-1])]
    t = np.sqrt(np.interp(grid, wavelength, through))
    loop = attenuation * np.exp(-2j*np.pi*optical_length_nm*(1/grid - 1/anchor))
    return grid, abs((t-loop)/(1-t*loop))**2, fsr, anchor/linewidth

grid, modeled, fsr, q = estimate_ring(wavelength, power, SETTINGS["ring_model"])
np.savez(Path(REMOTE_WORK, "ring_estimate.npz"), wavelength_nm=grid, through_power=modeled,
         coupler_wavelength_nm=wavelength, coupler_through_power=power)
report.update(model="calibrated lossless coupler estimate", calibration=SETTINGS["ring_model"],
              estimated_fsr_nm=float(fsr), estimated_loaded_q=float(q))
"""
