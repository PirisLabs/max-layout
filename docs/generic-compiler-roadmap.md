# Generic Max Layout compiler roadmap

This plan expands [Phase 5 of the simulation specification](simulation-spec-requirements.md#phase-5--expand-coverage).
It starts from `prompt-fsp/20-dynamic-clarification`. The phases describe planned
work. Branch numbers identify reviewable changes, so a phase can span two branches.

**Milestone A implemented** on branches 21–23. See the
[layout example](../examples/connected_layout.json) and
[verification notes](schema-validation.md#layout-export). Milestone B is implemented offline on branches 24–25. Licensed builds remain unverified.

**Milestone C implemented offline** on branches 26–31. See the
[compiler examples and limits](../README.md#explicit-ports-rf-and-experiments).
The source adapter uses a guided input port for explicit circuits. The
benchmark covers nine scripted cases. Live model accuracy, licensed project
reopening and measurement tolerances on real designs still need verification.
The sweep budget includes replay. Adjoint jobs have an iteration limit only.

| Milestone | Phases | Deliverable | Estimated engineering days |
|---|---|---|---:|
| A | 21–23 | Resolved designs, capability checks and GDS export | 5–10 |
| B | 24 | Standalone optical drivers for verified automatic-port devices | 6–11 |
| C | 25–29 | Explicit topology, RF, measurements, sweeps and agent evaluation | 18–35 |
| **Total** | **21–29** | | **29–56** |

Estimates exclude licence availability and solver runtime. The largest unknowns
are GUI-dependent settings, port placement and verification on real installations.

## Starting point

At the start of this plan the standalone compiler accepted one Grating coupler on the TFLN on
SiO2 preset with overrides. The agent can prepare a wider range of JSON designs
using `--json-only`. The catalog describes application capabilities. Track
standalone compiler verification separately for each workflow.

| Catalog coverage at the start of this plan | Kinds |
|---|---:|
| Registered / visible to the agent | 78 / 66 |
| GDS-capable | 68 |
| Optical with automatic ports / requiring explicit ports | 12 / 21 |
| RF FDTD / RF FDE targets | 6 / 1 |
| Simulation objects | 10 |

Categories overlap. Recompute counts from `schema/catalog.json` when definitions change.

## Architecture and shared rules

English requests and handwritten JSON enter the same pipeline. Validate the spec,
resolve it into Max Layout components, select a compatible exporter and check
the actual output before presenting the design for approval.

- Keep `src/max_layout/spec_compiler.py` as the compatibility entry point.
  Put shared design, importer, capabilities, dispatch, layout, optical, RF,
  analysis and runtime code under `src/max_layout/compiler/`.
- Reuse the application's geometry, configuration and export functions. Extract
  GUI-dependent logic into shared functions that work without a Qt window.
- Treat JSON as untrusted. Bound geometry expansion, reject unsupported fields
  and stop on any setting the exporter would silently change or discard.
- Keep geometry editable in JSON. Recompile after edits. Retain the checked
  artifacts for the approved revision and use a fresh output directory.
- Keep offline compilation, licensed project creation and solving separate.
  Building can calculate port modes and consume a licence. Require explicit
  approval for paid execution. Preserve build-only defaults and explicit solving.
- Update tests, documentation, schema artifacts and distribution packages on
  each branch as applicable. Run schema drift checks and the full suite in CI.

## Milestone A — Import and layout

### Phase 21 — Generic design importer

**Branch** `prompt-fsp/21-generic-design-importer` · 2–4 days

Create a headless `import_spec(spec)` using `ComponentFactory`, the existing
port resolver and material stack logic. Resolve defaults and overrides, map
external IDs to internal UIDs, apply transforms and layer assignments, and
resolve connections and object parents. Share placement logic with validation.

Return a resolved design containing components, simulation objects, material
layers, simulation settings, target UID, reports and warnings.

**Done when** every registered kind has a construction test or a documented
rejection. Defaults, layers and connected coordinates match the app. Large
inputs fail safely. Existing grating parity tests still pass without Lumerical.

### Phase 22 — Capability-driven dispatch

**Branch** `prompt-fsp/22-compiler-capabilities` · 1–2 days

Add machine-readable support per output and workflow. Distinguish what the app
can build, what the standalone compiler has verified offline and what has passed
a licensed test. Expose these distinctions to the agent. Route layout-only
requests to layout export and optical or RF requests to their solver adapters.

**Done when** the CLI and agent make the same selection, reject unsupported
combinations before approval and explain which requirement prevents export.
A new kind can reuse a compatible adapter and its tests.

### Phase 23 — Layout and GDS export

**Branch** `prompt-fsp/23-layout-gds-compiler` · 2–4 days

Reuse `gds/build.py` and `gds/export.py` through `resolve_and_build` and
`generate_python_export`. Produce `design.json`, `layout.py`, `layout.gds`
and a manifest recording resolved settings, warnings and outputs.

**Done when** all 68 GDS-capable kinds have been exercised and exceptions
recorded. Read GDS back with gdstk and compare polygons, layers, bounding boxes
and connections with the app. Include a straight joined to a 90° Euler bend,
mirrored components, marks and test structures. No solver licence is needed.

## Milestone B — Optical simulation

**Offline verification** covers all 12 automatic-port kinds at default placement
and with 90° rotation plus mirroring. Tests compare exported data against the
Qt editor and execute each standalone build with a simulated lumapi. The
1x2 MMI and grating analyses use synthetic results. These tests establish
export parity, not physical accuracy.

**Pending licensed checks** include building and reopening Straight and 1x2 MMI.
On an authorized workstation with the test dependencies and lumapi available,
the following opt-in check consumes a licence for CAD and port calculations.
It opens a fresh session to check the saved region, ports and monitors. It skips solving.

```bash
MAX_LAYOUT_LICENSED_BUILD=1 PYTHONPATH=src python -m pytest -q tests/test_compile_spec.py -k reopen_licensed_project
```

### Phase 24 — Generic optical FDTD compiler

**Branches** `prompt-fsp/24-optical-export-core` · 3–5 days and
`prompt-fsp/25-optical-auto-ports` · 3–6 days

1. Extract export scope, stack selection, wavelength range, boundaries, mesh,
   simulation time, resources and device defaults from the window and dialog.
2. Use `automatic_simulation_companions` for supported targets. Check source,
   receiver and monitor placement after transforms.
3. Feed the resolved components and configuration into
   `lumerical.simulation_payload`. Replace grating-only completeness checks
   with checks for each workflow.
4. Separate project building and saving from optional solving and analysis.
   Preserve `design.py`, `--run`, `--cpu` and isolated output directories.

Roll out Grating coupler, Straight and 1x2 MMI first. Then verify Taper, Euler
bend, S-bend, GC-SOI and Linear Slab Etch. Finish with Cascaded MMI,
MMI + Reference and both MZI modulator variants. Warn about large 3D domains.

**Done when** each enabled device matches the app's geometry, materials, ports,
sources, monitors, bounds and settings. Syntax-check generated Python and verify
build-only behavior. As soon as Straight and MMI pass offline parity, build and
reopen representative FSPs on a licensed installation. Record any pending
licensed checks separately.

## Milestone C — Topology, RF, results and evaluation

**Open Milestone C work** — Support both MZI modulators with edge-coupler
tapers. Map the end guides on layers 7, 12 and 13 to verified stack materials
and check both ports and boundary extensions before enabling these designs.
Automatic ports on unmapped end guides still block export.

**Licensed regression checks** — Run the Straight and MMI build/reopen
tests in `tests/test_compile_spec.py` with `MAX_LAYOUT_LICENSED_BUILD=1`.
Solve a short Straight and check that transmitted power is close to unity
and reflection is small. Repeat a trusted grating run at the same mesh,
wavelengths and stack, then compare spectra against its baseline. The access
guide extensions may change earlier results.

### Phase 25 — Explicit ports and multi-component simulations

**Branch** `prompt-fsp/26-explicit-port-topology` · 4–8 days

Support explicit sources, ports and monitors, starting with a ring and bus
waveguide, then edge couplers and connected circuits. Resolve parent UIDs,
port order, direction and export scope. Distinguish internal connections from
exposed ports. Define how explicit objects replace automatic companions.

**Done when** duplicate, disconnected and misplaced ports are detected, the
simulation region covers the intended geometry, and invalid setups explain
which component or object needs attention.

### Phase 26 — RF compiler

**Branch** `prompt-fsp/27-rf-compiler` · 4–8 days

Extract standalone project construction from `lumerical_rf.py` and use
`rf_defaults.py` for per-kind settings. Start with uniform CPW in FDE
(`.lms`). Cover the six FDTD targets (`.fsp`), including bends, tapers,
open and short circuits and supported segmented electrodes.

**Done when** solver choice, frequency range, materials, port strategy and
resources match the app's RF notebooks. Test representative FDE and FDTD
project builds separately on licensed installations.

### Phase 27 — Measurements and results

**Branch** `prompt-fsp/28-measurement-framework` · 4–8 days

Reuse grating and MMI analysis first. Extend to transmission and reflection,
ring resonance, Q and FSR, edge coupling, RF impedance, effective index and
attenuation where the simulation provides the required data. Record metrics,
units, sample conditions, runtime, memory and status in `report.json`.

**Done when** each enabled measurement has reference data and a numerical
tolerance. Reject unavailable reports before approval. Build-only exports
must identify deferred measurements and never claim simulated results.

### Phase 28 — Sweeps and optimization

**Branch** `prompt-fsp/29-sweeps-optimization` · 3–6 days

Reuse the existing sweep, multi-GPU and supported adjoint optimization
exporters. Check ranges, sample counts, objectives, supported devices and
resource budgets. Preview the workload before requesting execution approval.

**Done when** a pitch sweep from 700 to 900 nm by 20 nm and a fill-factor
sweep from 0.30 to 0.70 by 0.05 yield exactly 11 × 9 = 99 configurations.
Reject unsupported combinations. Enforce approved run limits.

### Phase 29 — Agent integration and evaluation

**Branches** `prompt-fsp/30-agent-integration` and
`prompt-fsp/31-compiler-benchmark` · 3–5 days combined

Expose new capabilities as each adapter lands. Generalize
`check_compiler_support` and `compile_spec`. Add discovery for supported
outputs and reports, geometry checks and workload estimates. Keep final
approval local and tied to the reviewed revision.

**Done when** the benchmark covers clear requests, missing information,
contradictions, edits, unsupported requirements and multiple component
families. Record separate scores for intent preservation, JSON and physics
validation, geometry parity, offline compilation, licensed project creation
and measured accuracy. Report model calls, latency and cost. Separate scripted
tests from live model scores.

## Verification and post-training

Extend the app comparison in `tests/test_compile_spec.py`. Compare actual
payloads and geometry rather than generated source text. Keep these checks
independent so a successful compile cannot mask a wrong engineering value.

| Check | Evidence | Licence |
|---|---|---|
| Schema and physics | Valid and invalid reference specs | No |
| Import and layout | App placement, polygons and GDS readback | No |
| Simulation setup | App notebook payload parity | No |
| Python driver | Syntax checks and runtime stand-ins | No |
| Project creation | Build and reopen FSP or LMS | Yes |
| Engineering accuracy | Measured results against reference tolerances | Yes |

Collect baseline data from Milestone A onward. Before fine-tuning, compare
existing models on held-out prompts and reference designs. Treat validation
and compilation as partial evidence of correctness. Decide whether to train
from measured failure rates, latency and cost.
