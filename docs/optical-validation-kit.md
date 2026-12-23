# Optical inspection kit

The archive contains 42 reference designs, their English prompts and standalone
Python drivers. These are compiler fixtures. They do not come from a live
endpoint run. The eight clarification and rejection cases have no projects.

Extract the ZIP into a writable directory on a licensed Lumerical FDTD host.
Use Python with NumPy and the installation's lumapi module available to the
interpreter and its subprocess. No Max Layout installation or endpoint key is
needed. Start with one straight waveguide from the extracted directory.

```sh
python check_optical_fsp.py 01 straight-check
```

The command opens licensed CAD sessions, builds the inspection project,
reopens it and checks for one FDTD region and each expected named port and
monitor. It never requests a solve. Use a new output directory per run.
Keep the generated FSP, console output and reopen.json with the installed
Lumerical version. A successful reopen verifies named objects only. Material
accuracy, fields, convergence and physical results require separate checks.

To regenerate the archive from the optical worktree in the test environment,
run `python scripts/package_optical.py /tmp/optical-inspection.zip`.
