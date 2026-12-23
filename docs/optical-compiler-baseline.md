# Optical compiler baseline

This line starts at `prompt-fsp/32-simulation-safeguards` (`cbb8067`).
Its acceptance path is English request → reviewed `design.json` → standalone
`design.py` → Lumerical project → measured response. The layout-analysis
work remains on `prompt-fsp/43-tool-baseline`.

## Offline regression

Run from this worktree with the repository's Python test dependencies.

```sh
PYTHONPATH=src QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_optical_pipeline.py
```

The five cases cover a straight, 90° Euler bend, taper, 1×2 MMI and TFLN
grating coupler. The CLI receives real prompts and scripted tool calls.
Only the expected fixture can pass the test review callback. The test
compares the serialized JSON with the fixture, recompiles it, opens and
resaves the native project in Max Layout, and runs the generated Python
in both build-only and CPU solve modes against a fake Lumerical API.
The synthetic spectra distinguish transmission from reflection, check
MMI output sums and verify fiber reflection as squared amplitude.
No physical performance or live model accuracy follows from these checks.

The recording stub captures the requested scene at inspection save and
immediately before the synthetic CPU run. Both snapshots must match the
fixture domain, PML boundaries, stack depths and materials, mesh checks,
port locations and directions, launch mode, wavelength band, sampling and
monitor planes. The test converts layer-builder vertices back to layout
coordinates and checks them against the compiled polygons. It checks the
extra waveguide leads separately, including the 1 pm facet overlap.
The stub cannot verify whether Lumerical accepts these calls, resolves
the material database or builds the intended fields. Its placeholder
project files cannot be opened as genuine FSP projects.

## Live translation and review

An authorized Piris request uses the normal interactive human review flow.
Use a fresh output directory. Inspect units, stack, polarization, ports,
excitation and requested measurements before approving.

```sh
python scripts/prompt_to_spec.py --prompt-file examples/tfln_grating_request.txt --verify -o grating-review
```

## Licensed verification

On a licensed host with the real `lumapi` importable, run the five
build-only cases in fresh CAD sessions. This can consume licenses and
calculate port modes. It does not start a full FDTD solve.

```sh
MAX_LAYOUT_LICENSED_BUILD=1 PYTHONPATH=src python -m pytest -q tests/test_optical_pipeline.py -k licensed_optical_reopen
```

With authorization for one CPU solve, set
`MAX_LAYOUT_STRAIGHT_POWER_TOLERANCE` to the engineer-approved absolute
power fraction. The following test checks the 50 µm straight at 1310 nm
for near-unit transmission, small reflection and passive power balance.
Preserve the printed report and project before pytest cleans old runs.

```sh
MAX_LAYOUT_LICENSED_STRAIGHT_SOLVE=1 PYTHONPATH=src python -m pytest -s tests/test_optical_pipeline.py -k licensed_straight_solve
```

A single solve is a smoke test. Compare against a refined mesh and a
trusted editor export under identical material and launch settings before
making accuracy claims. Record solver version, mesh, resource settings,
spectra and tolerances. Keep the other four physical comparisons pending
until engineer reference results are available.

## Endpoint benchmark

From this worktree, run the five public prompts three times each.

```sh
uv run --no-project --with openai --with jsonschema --with numpy \
  --with gdstk --with PySide6 --with matplotlib --with pytest \
  python scripts/benchmark_optical.py --scripted --repeat 3 --output /tmp/optical-replay.jsonl
```

Replace `--scripted` with `--live` and choose a fresh output path for
billable calls using PIRIS_API_KEY, PIRIS_API_URL and PIRIS_MODEL. Use
`--case straight --repeat 1` for a smoke test. Each attempt starts a new
session and stops at review. The benchmark compares the resolved compiler
payload and reports, verifies a temporary export in the editor and runs
the generated driver against the recording stub. No proposal is approved.
The JSONL log retains draft specifications, tool names, call counts,
stages and outcomes. Each completed attempt is flushed independently.
Clarifications and infrastructure errors count as unsuccessful attempts
and are reported separately. Any unsuccessful attempt yields exit code 1.
Only live runs measure endpoint performance.
