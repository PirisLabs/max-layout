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
             "bandwidth_1db": "nm", "bandwidth_3db": "nm", "estimated_fsr_nm": "nm",
             "coupling_efficiency_db": "dB", "waveguide_total_transmission_db": "dB"}
    if "simulation_time_fs" in SETTINGS:
        report.update(mesh_accuracy=SETTINGS["mesh_accuracy"], simulation_time_fs=SETTINGS["simulation_time_fs"],
                      mesh_convergence="unchecked", field_decay="auto_shutoff",
                      driver_sha256=driver_digest, refined_mesh=options.refine_mesh)
        if baseline is not None:
            changes = {k: None if report[k] is None else abs(report[k] - baseline[k])
                       for k in INPUT_SPEC["report"]}
            # An absolute Q tolerance is meaningless beside power fractions.
            if changes.get("estimated_loaded_q") is not None:
                changes["estimated_loaded_q"] /= baseline["estimated_loaded_q"]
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

OPTICAL = """
report = {}
if INPUT_SPEC.get("report"):
    source, receiver = sorted(PORTS, key=lambda p: p["order"])
    target = SETTINGS.get("target_wavelength_um", (SETTINGS["wavelength_start_um"] +
                          SETTINGS["wavelength_stop_um"]) / 2) * 1000
    for port in (receiver, source):
        reflection = port is source
        keys = {"reflection"} if reflection else {"transmission", "rib_taper_transmission"}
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
        report.update({key: values[key] for key in requested})
"""
