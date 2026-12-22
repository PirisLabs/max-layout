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
    report.update(status="partial" if any(report[k] is None for k in INPUT_SPEC["report"]) else "solved",
                  units={k: units.get(k, "1") for k in INPUT_SPEC["report"]},
                  runtime_s=time.perf_counter() - _started, peak_driver_rss_bytes=peak,
                  resource=SETTINGS["resource_mode"], conditions=INPUT_SPEC.get("wavelength", INPUT_SPEC["simulation"]))
    Path(REMOTE_WORK, "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report)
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
def ring_metrics(wavelength, power, target):
    # Loaded Q from the full width at half dip depth between adjacent peaks.
    dips = np.flatnonzero((power[1:-1] < power[:-2]) & (power[1:-1] < power[2:])) + 1
    result = dict(resonance_nm=None, loaded_q=None, fsr_nm=None)
    if not len(dips) or not np.all(np.isfinite(power)):
        return result
    i = dips[np.argmin(abs(wavelength[dips] - target))]
    result["resonance_nm"] = float(wavelength[i])
    neighbors = abs(wavelength[dips[dips != i]] - wavelength[i])
    if neighbors.size:
        result["fsr_nm"] = float(neighbors.min())
    left = max((d for d in dips if d < i), default=0)
    right = min((d for d in dips if d > i), default=len(power)-1)
    baseline = min(max(power[left:i]), max(power[i+1:right+1]))
    half = (power[i] + baseline) / 2
    a = np.flatnonzero(power[left:i] >= half)[-1] + left
    b = np.flatnonzero(power[i+1:right+1] >= half)[0] + i + 1
    low = np.interp(half, power[[a+1,a]], wavelength[[a+1,a]])
    high = np.interp(half, power[[b-1,b]], wavelength[[b-1,b]])
    if high - low >= 2 * max(np.diff(wavelength[a:b+1])):
        result["loaded_q"] = float(wavelength[i] / (high-low))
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
        keys = {"reflection"} if reflection else {"transmission", "edge_mode_transmission",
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
        values = dict(transmission=value, reflection=value, edge_mode_transmission=value)
        if requested & {"resonance_nm", "loaded_q", "fsr_nm"}:
            values.update(ring_metrics(wavelength, power, target))
        report.update({key: values[key] for key in requested})
"""
