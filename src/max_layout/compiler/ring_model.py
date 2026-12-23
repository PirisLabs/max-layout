"""Coupled-ring estimate from a local bus/arc solve plus calibrated loss and phase."""
import math

import numpy as np

from ..lumerical import add_optical_cost

ARC_MONITOR = "ring_arc_power"


def coupler_payload(spec, design, payload):
    """Reduce a checked full-ring payload to the coupling region."""
    model = spec["ring_model"]
    component, = design.components
    p = component["params"]
    if (p["resonator_count"] != 1 or p["add_grating_couplers"] or component["orientation_deg"]
            or component["mirrored"] or p["resonator_layer"] != p["layer"] or len(design.objects) != 2):
        raise ValueError("ring_model needs one unrotated, single-layer ring with two bus ports and no gratings")
    cfg = payload["SETTINGS"]
    if set(spec["simulation"]) - {"domain", "target", "tfln_crystal_cut", "propagation_direction",
                                  "simulation_time_fs", "mesh_accuracy", "auto_shutoff_min",
                                  "pml_profile", "resource_mode", "dt_stability_factor"}:
        raise ValueError("Use the basic optical simulation settings with ring_model")
    if cfg["frequency_points"] < 3:
        raise ValueError("ring_model needs at least 3 frequency points")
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
    # The arc is 5 um further from the bus here. A flux plane captures all power
    # in the tilted arc without selecting a mode, and stops well short of the bus.
    source, receiver = sorted(payload["PORTS"], key=lambda port: port["order"])
    payload["MONITORS"] = [{
        "name": ARC_MONITOR, "monitor geometry": "surface", "plane normal": "X", "distance_um": 0.0,
        "x span": 0.0, "y span": width + gap + 5, "z span": receiver["z_span_um"],
        "monitor_kind": "Power monitor", "orientation_deg": 0.0,
        "center": [receiver["center"][0], side * (bus/2 + gap + width/2 + 5)],
        "component_uid": -1, "parent_component_uid": component["uid"]}]
    minimum = max(10000, math.ceil(4*outer*model["group_index"]/0.299792458 + 2000))
    requested = spec["simulation"].get("simulation_time_fs", minimum)
    if requested < minimum:
        raise ValueError(f"simulation_time_fs must be at least {minimum} for this coupler")
    cfg["simulation_time_fs"] = requested
    cfg["ring_model"] = dict(model, perimeter_um=2*math.pi*radius)
    payload["EXPORT_WARNINGS"] = [
        "Coupler-only solve. Q and FSR are estimates that use the supplied group index, loss and "
        "resonance as constants. Unresolved coupler loss is reported as a lower Q.",
        "project.json keeps the full ring. Exporting a notebook from the editor builds the full-ring simulation."]
    return add_optical_cost(payload)


MODEL = """
def estimate_ring(wavelength, through, coupled, calibration):
    # All-pass response with a phase anchor. No absolute resonance prediction.
    if (len(wavelength) < 3 or np.any(np.diff(wavelength) <= 0)
            or not np.all(np.isfinite(through)) or not np.all(np.isfinite(coupled))
            or np.any(through <= 0) or np.any((coupled <= 0) | (coupled >= 1))):
        raise ValueError("Invalid coupler power spectrum")
    if np.max(abs(1 - through - coupled)) > .02:
        raise ValueError("Through and coupled power do not account for 98-102% of the input")
    length = calibration["perimeter_um"]
    optical_length_nm = 1000 * calibration["group_index"] * length
    anchor = calibration["resonance_nm"]
    if not wavelength[0] < anchor < wavelength[-1]:
        raise ValueError("Calibration resonance outside measured band")
    attenuation = 10 ** (-calibration["loss_db_cm"] * length / 200000)
    fsr = anchor**2 / optical_length_nm

    def width(self_coupling):
        product = np.sqrt(self_coupling) * attenuation
        ratio = (1-product)/(2*np.sqrt(product))
        if not 0 < ratio < 1:
            raise ValueError("No resolved high-finesse resonance")
        return 2 * fsr * np.arcsin(ratio) / np.pi

    # Weak coupling is a small number measured directly, not 1 minus a large one.
    kappa = np.interp(anchor, wavelength, coupled)
    linewidth = width(1 - kappa)
    # Lower bound if any missing power is lost on every pass of the coupler.
    lossy = width(min(1 - kappa, np.interp(anchor, wavelength, through)))
    # Sample the calibrated dip finely even when the requested band is wide.
    grid = np.unique(np.r_[np.linspace(wavelength[0], wavelength[-1], 20001),
                           anchor + linewidth * np.linspace(-10, 10, 1001)])
    grid = grid[(grid >= wavelength[0]) & (grid <= wavelength[-1])]
    t = np.sqrt(1 - np.interp(grid, wavelength, coupled))
    loop = attenuation * np.exp(-2j*np.pi*optical_length_nm*(1/grid - 1/anchor))
    return grid, abs((t-loop)/(1-t*loop))**2, fsr, anchor/linewidth, anchor/lossy


def _spectrum(data, key):
    wavelength = np.asarray(data["lambda"]).ravel() * 1e9
    power = abs(np.asarray(data[key]).ravel())
    if power.size != wavelength.size or not wavelength.size:
        raise ValueError("Expected one power sample per wavelength")
    order = np.argsort(wavelength)
    return wavelength[order], power[order]

calibration = SETTINGS["ring_model"]
receiver = max(PORTS, key=lambda p: p["order"])
wavelength, through = _spectrum(
    fdtd.getresult("FDTD::ports::" + receiver["name"], "expansion for port monitor"), "T_out")
arc_wavelength, coupled = _spectrum(fdtd.getresult("ARC_MONITOR", "T"), "T")
coupled = np.interp(wavelength, arc_wavelength, coupled)
def _at(values):
    value = float(np.interp(calibration["resonance_nm"], wavelength, values))
    return value if np.isfinite(value) else None
report = dict(model="calibrated coupler estimate", calibration=calibration,
              sample_nm=calibration["resonance_nm"],
              through_power=_at(through), coupled_power=_at(coupled),
              coupler_power_balance=_at(through + coupled),
              estimated_loaded_q=None, estimated_fsr_nm=None)
np.savez(Path(REMOTE_WORK, "coupler.npz"), wavelength_nm=wavelength, through_power=through,
         coupled_power=coupled)
try:
    grid, modeled, fsr, q, q_low = estimate_ring(wavelength, through, coupled, calibration)
except ValueError as exc:
    report["estimate_withheld"] = str(exc)
else:
    np.savez(Path(REMOTE_WORK, "ring_estimate.npz"), wavelength_nm=grid, through_power=modeled)
    report.update(estimated_fsr_nm=float(fsr), estimated_loaded_q=float(q),
                  estimated_loaded_q_lower=float(q_low))
""".replace("ARC_MONITOR", ARC_MONITOR)
