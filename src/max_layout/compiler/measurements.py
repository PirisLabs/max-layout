"""Shared result code embedded verbatim so drivers need no Max Layout installation."""
START = """
import time
import json
import sys
_started = time.perf_counter()
"""

FINALIZE = """
if INPUT_SPEC.get("report"):
    peak = None
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    except (ImportError, AttributeError):
        pass
    units = {"Z0_ohm": "ohm", "loss_db_per_m": "dB/m", "loss_db_per_cm": "dB/cm",
             "S11_phase_deg": "degree", "S21_phase_deg": "degree",
             "bandwidth_1db": "nm", "bandwidth_3db": "nm", "resonance_nm": "nm",
             "fsr_nm": "nm", "coupling_efficiency_db": "dB", "waveguide_total_transmission_db": "dB"}
    if "simulation_time_fs" in SETTINGS:
        report.update(mesh_accuracy=SETTINGS["mesh_accuracy"], simulation_time_fs=SETTINGS["simulation_time_fs"],
                      mesh_convergence="unchecked", field_decay="auto_shutoff",
                      driver_sha256=driver_digest, refined_mesh=options.refine_mesh)
        if baseline is not None:
            keys = list(INPUT_SPEC["report"])
            if "ring_model" in SETTINGS:
                keys += ["estimated_loaded_q", "estimated_fsr_nm"]
            changes = {k: None if report[k] is None else abs(report[k] - baseline[k]) for k in keys}
            passed = all(v is not None and v <= options.tolerance for v in changes.values())
            report.update(mesh_convergence="passed" if passed else "failed",
                          absolute_changes=changes, absolute_tolerance=options.tolerance)
    status = "partial" if any(report[k] is None for k in INPUT_SPEC["report"]) else "solved"
    if report.get("mesh_convergence") == "failed":
        status = "not_converged"
    report.update(status=status,
                  units={k: units.get(k, "1") for k in INPUT_SPEC["report"]},
                  runtime_s=time.perf_counter() - _started, peak_driver_rss_bytes=peak,
                  resource=SETTINGS["resource_mode"], conditions=INPUT_SPEC.get("wavelength", INPUT_SPEC["simulation"]))
    Path(REMOTE_WORK, "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report)
    if report.get("mesh_convergence") == "failed":
        raise RuntimeError("Mesh comparison failed. Review report.json before using results.")
"""

RF = """
report = {}
if INPUT_SPEC.get("report"):
    frequencies = np.asarray(RF_RESULT_ARRAYS["frequency_hz"]).ravel()
    index = int(np.argmin(abs(frequencies - SETTINGS["target_frequency_ghz"] * 1e9)))
    report["sample_ghz"] = float(frequencies[index]) / 1e9
    for key in INPUT_SPEC["report"]:
        value = np.asarray(RF_RESULT_ARRAYS[key]).ravel()[index]
        report[key] = (None if not np.isfinite(value) else
                       dict(real=float(value.real), imag=float(value.imag)) if np.iscomplexobj(value)
                       else float(value))
"""

RING = """
def ring_metrics(wavelength, power, target, trip_fs, duration_fs):
    # Estimate resolved, isolated dips only. All wavelengths are nm.
    result = dict(resonance_nm=None, loaded_q=None, fsr_nm=None)
    if (len(power) < 17 or len(power) != len(wavelength) or trip_fs <= 0
            or duration_fs < 16 * trip_fs or not np.all(np.isfinite(power))
            or not np.all(np.isfinite(wavelength)) or np.any(np.diff(wavelength) <= 0)):
        return result
    # c in nm/fs. Reject aliased spectra even if the aliased dips look clean.
    spacing = np.diff(wavelength)
    if np.max(abs(np.diff(299.792458 / wavelength))) * trip_fs > 1/16 + 1e-10:
        return result
    candidates = np.flatnonzero((power[1:-1] < power[:-2]) & (power[1:-1] <= power[2:])) + 1
    dips = {}
    for i in candidates:
        expected = wavelength[i]**2 / (299.792458 * trip_fs)
        left, right = np.searchsorted(wavelength, wavelength[i] + np.array([-.45,.45])*expected)
        if left >= i or right <= i+1:
            continue
        baseline = min(max(power[left:i]), max(power[i+1:right]))
        depth = baseline - power[i]
        if depth < max(.01, .02*baseline):
            continue
        half = (power[i] + baseline) / 2
        a = np.flatnonzero(power[left:i] >= half)[-1] + left
        b = np.flatnonzero(power[i+1:right] >= half)[0] + i + 1
        low = np.interp(half, power[[a+1,a]], wavelength[[a+1,a]])
        high = np.interp(half, power[[b-1,b]], wavelength[[b-1,b]])
        if high-low < 4 * max(spacing[a:b]) - 1e-10:
            continue
        q = wavelength[i] / (high-low)
        if q > duration_fs * 299.792458 / (4 * wavelength[i]):
            continue
        if dips and wavelength[i] - wavelength[next(reversed(dips))] < .7*expected:
            return result
        dips[i] = q
    if not dips:
        return result
    i = min(dips, key=lambda j: abs(wavelength[j]-target))
    result.update(resonance_nm=float(wavelength[i]), loaded_q=float(dips[i]))
    neighbors = [abs(wavelength[j]-wavelength[i]) for j in dips if j != i]
    expected = wavelength[i]**2 / (299.792458 * trip_fs)
    if neighbors and .7 * expected <= min(neighbors) <= 1.45 * expected:
        result["fsr_nm"] = float(min(neighbors))
    return result
"""

OPTICAL = RING + """
report = {}
if INPUT_SPEC.get("report"):
    source, receiver = sorted(PORTS, key=lambda p: p["order"])
    target = SETTINGS.get("target_wavelength_um", (SETTINGS["wavelength_start_um"] +
                          SETTINGS["wavelength_stop_um"]) / 2) * 1000
    for port in (receiver, source):
        reflection = port is source
        keys = {"reflection"} if reflection else {"transmission", "rib_taper_transmission",
                                                   "resonance_nm", "loaded_q", "fsr_nm"}
        requested = keys.intersection(INPUT_SPEC["report"])
        if not requested:
            continue
        data = fdtd.getresult("FDTD::ports::" + port["name"], "expansion for port monitor")
        wavelength = np.asarray(data["lambda"]).ravel() * 1e9
        power = np.abs(np.asarray(data["T_out"]).ravel())
        if power.size != wavelength.size or not wavelength.size:
            raise ValueError("Expected one modal power sample per wavelength")
        order = np.argsort(wavelength)
        wavelength, power = wavelength[order], power[order]
        index = int(np.argmin(abs(wavelength - target)))
        report["sample_nm"] = float(wavelength[index])
        value = float(power[index]) if np.isfinite(power[index]) else None
        values = dict(transmission=value, reflection=value, rib_taper_transmission=value)
        if requested & {"resonance_nm", "loaded_q", "fsr_nm"}:
            values.update(ring_metrics(wavelength, power, target, SETTINGS["ring_roundtrip_fs"],
                                       SETTINGS["simulation_time_fs"] if SETTINGS["ring_count"] == 1 else 0))
        report.update({key: values[key] for key in requested})
"""
