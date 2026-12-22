# Max Layout simulation specifications and prompt interface

Draft 3 · 2026-12-21

## 1. Goal

An engineer describes a device in English, reviews a JSON specification and
exports a Python notebook. Running that notebook through the existing private
Lumerical environment creates the FSP. The model supplies data only. Handwritten
specs use the same validator and exporter.

The first product (phase 4) covers one TFLN grating coupler. The long-term
scope includes editable projects, GDS and the component families below.
Listing a kind here does not enable it in the compiler.

## 2. What "all components" means

All 78 component kinds are in scope, but not all can be simulated the same way.
Markers have nothing to simulate, and a 10 mm MZI is not a practical 3D FDTD job.

Count definitions separately from library entries. At revision `a21bf6b` the
78 definitions comprise 32 optical device kinds (A and C excluding the mixed
`MZI + CPW module`), one mixed module, 11 RF kinds (including RF test block),
12 optical test blocks, 12 layout utilities and 10 simulation objects. The GUI
hides 11 legacy optical test blocks and the combined Fiber port. Its 66 entries
include 34 photonic entries (32 devices plus Boolean geometry and Photonic test
block), 12 RF entries (including the mixed module), 11 utilities and 9 simulation
objects. Appendix A groups by export behavior instead.

A notebook can be generated without usable excitation. The validator must
check the actual simulation setup even if the generator accepts the geometry.

| Group | Kinds | Layout | Simulation today | Required |
| --- | ---: | --- | --- | --- |
| A. Optical, automatic ports | 12 | Yes | Yes; 3 are very long | Support; size check |
| B. RF, supported by RF exporter | 7 | Yes | Yes | Support |
| C. Optical, no automatic ports | 21 | Yes | No usable source | Add port rules |
| D. RF, not supported by RF exporter | 3 | Yes | Rejected | Extend RF exporter |
| E. Test blocks | 13 | Yes | Not meaningful as a whole | Simulate one chosen device |
| F. Layout only | 12 | Yes | Not applicable | Reject simulation clearly |
| G. Ports, sources, monitors | 10 | Not in GDS | Used by other groups | Use inside simulation specs |
| **Total** | **78** | | | |

Appendix A lists every kind. "Yes" means that notebook generation works; no
Lumerical run has been performed as part of this work.

## 3. Phases

| Phase | Work and sequence |
| --- | --- |
| 1. Format and validation | Support one `Grating coupler` with explicit numeric geometry. Define the schema, units, validation errors, capability checks and reference fixtures. |
| 2. Headless compiler | Extract shared GUI placement and configuration logic. Export single and sequential sweep notebooks. Compare with the GUI and inspect a real FSP before any model work. |
| 3. Physics and results | Compute initial pitch before export. Analyze reflection, coupling and bandwidth separately after a solve. |
| 4. First usable product | Freeze prompt tests first. Use an existing model to draft JSON, request missing inputs, preview and export. Begin with single-turn generation plus clarification. Defer general multi-turn editing. |
| 5. Family expansion | Add Straight, then 1x2 MMI, one edge coupler, then Ring + feedline. Extend the benchmark and remaining layout, optical and RF coverage one family at a time. |
| 6. Optional small model | Benchmark off-the-shelf small models first. Train only for measured gaps. |
| 7. Job automation | Submit, monitor and recover approved runs and optimization loops using existing notebook workflows. |

Phases 1–4 exclude standalone Python scripts, local FSP creation, automatic job
submission, Tidy3D and new geometry generators. Local execution would require
a separate export path. Treat 3–6 weeks for phases 1–4 as optimistic until the
shared placement code, private launcher access and review availability are
confirmed. Track multi-turn editing separately.

## 4. Spec format

One envelope is used for all components. The allowed `params` depend on `kind`.

**Layout with connected components**

```json
{
  "spec_version": 1,
  "task": "layout",
  "components": [
    {"id": "in", "kind": "Straight", "params": {"length": 50}},
    {"id": "split", "kind": "1x2 MMI", "connect": {"port": "input", "to": "in.output"}}
  ],
  "assumptions": []
}
```

**Grating sweep draft (phase 3 reporting)**

```json
{
  "spec_version": 1,
  "task": "simulate",
  "components": [{
    "id": "gc", "kind": "Grating coupler", "orientation_deg": 0,
    "params": {"wg_width": 1.2, "N": 25, "pitch": 0.8, "fill_factor": 0.5,
               "angle_theta": 7, "fiber_offset": 5}
  }],
  "simulation": {
    "domain": "optical", "target": "gc", "mode": "sweep", "ports": "auto",
    "stack": {"ln_thickness_um": 0.4, "etch_depth_um": 0.2,
              "box_thickness_um": 4.0, "tfln_crystal_cut": "X",
              "upper_cladding": "air", "propagation_axis": "simulation +X"},
    "fiber_mfd_um": 9.2, "waveguide_mode": "TE0",
    "band": {"wavelength_start_um": 1.26, "wavelength_stop_um": 1.36,
             "frequency_points": 101},
    "sweep": [
      {"parameter": "pitch", "start": 0.76, "stop": 0.84, "step": 0.02},
      {"parameter": "fill_factor", "start": 0.4, "stop": 0.6, "step": 0.05}
    ],
    "objective": {"metric": "coupling_efficiency", "wavelength_um": 1.31},
    "report": ["coupling_efficiency_db", "fiber_mode_reflection",
               "bandwidth_1db", "bandwidth_3db"]
  },
  "assumptions": [],
  "pending_confirmation": ["tfln_crystal_cut", "propagation_axis", "upper_cladding",
    "angle_theta", "fiber_offset", "fiber_mfd_um", "reflection_reference", "sweep"]
}
```

These are proposed schema examples. Component parameters use native names and
micrometers for lengths. The envelope groups inputs for the exporter. The
25 sweep cases are independent of the 25 teeth. Pitch and fill factor here are
illustrative numeric seeds. Phase 2 uses explicit values and existing coupling
output only. Phase 3 can derive a seed and propose new bounds before confirmation.
The draft above cannot run until the user resolves the listed choices. Record
confirmed values and their provenance separately from remaining defaults.
For X-cut the exporter maps the extraordinary axis to simulation Y. Verify
the propagation axis against the actual device orientation and crystal axes.
RF specs later use a frequency band in GHz and an RF stack.

## 5. Functional requirements

These describe eventual coverage. Section 8 controls each release. Disabled
kinds and modes return `unsupported` even if an underlying exporter exists.

### Format and capabilities

- **FR-1** Publish the format as a JSON Schema. Generate per-component parameters
  from `COMPONENT_SPECS` and `CHOICE_PARAMETERS`, so that they cannot drift.
- **FR-2** Require `spec_version` and reject unsupported versions.
- **FR-3** Keep one **capability registry** covering every kind: its group, solver,
  port rule, allowed modes, metrics and size limit. The validator, wrapper and
  documentation must all use it.
- **FR-4** Fail a test if a component exists without a registry entry. A new
  component must not become "supported" by accident.
- **FR-5** Provide a command that prints the capabilities of one or all kinds.

### Validation

- **FR-6** Reject unknown fields, kinds and parameters. Never ignore them.
- **FR-7** Check types, choices and physical limits for every component. A
  successful build is not sufficient: a CPW with a negative length, a negative
  gap or an unknown parameter builds today.
- **FR-8** Support rules between parameters, such as etch depth not exceeding film
  thickness.
- **FR-9** Return all errors at once, each with a field path, code and
  plain-English message.
- **FR-10** Use separate codes for `invalid` (wrong) and `unsupported` (valid, but
  not available for this component yet).

### Layout, all groups

- **FR-11** Accept any number of components, with positions, rotation, mirroring,
  arrays and port-to-port connections.
- **FR-12** Reject missing ports, incompatible connections and connection loops.
- **FR-13** Produce a project file that opens in the GUI, and optionally a GDS.
- **FR-14** Accept group G objects only in simulation specs.

### Simulation, common rules

- **FR-15** Call the existing generators; do not duplicate their simulation code.
- **FR-16** Require a valid source and the necessary receivers before generating a
  notebook. Missing ports are an error, not a warning.
- **FR-17** Accept `"ports": "auto"` where the registry has a port rule, and
  explicit ports, sources and monitors for any simulatable component.
- **FR-18** Report the simulation size before export. Reject anything above the
  component's limit unless explicitly overridden.
- **FR-19** Support these modes only where an exporter exists today:

  | Mode | Available for |
  | --- | --- |
  | `single` | Grating coupler first, other eligible kinds in phase 5 |
  | `sweep` | Optical components with sweepable parameters. No RF sweep exporter exists. |
  | `optimize` | `Grating coupler`, `GC-SOI` and `1x2 MMI` only |

- **FR-20** Never create sweep points beyond `stop`. Keep the existing limit of 300
  runs and warning above 25.

### Simulation, group rules

- **FR-21 (A)** Create the same ports, sources and monitors as the GUI. Apply the
  size check to `Cascaded MMI` and both modulators, which are over 1 mm long.
- **FR-22 (B)** Use the existing solver for each kind: mode solver for a uniform
  `CPW`, 3D FDTD for the others. Reject specs that mix them.
- **FR-23 (C)** Define port rules for each family: ring and racetrack, edge
  coupler, feedline, MZI, loopback, photonic crystal and slab taper. An isolated
  ring or racetrack has no bus waveguide, so it must require one or an explicit
  source.
- **FR-24 (C)** For devices too long for 3D FDTD, offer their sub-components
  instead. A circuit-level solver is not part of this project.
- **FR-25 (D)** Add `comb_RF_IDE`, `modulator_RF2` and `modulator_RF2_bridge` to
  the RF exporter, including reference planes and conductor roles.
- **FR-26 (E)** Require the spec to identify one device in the block, then apply
  that device's rules.
- **FR-27 (F)** Reject simulation with an explanation. `Boolean geometry` may be
  simulated only with explicit ports and layers.
- **FR-28** For components with both optical and RF parts, require `domain` and
  export one domain per notebook.

### Assumptions and traceability

- **FR-29** Record every value filled in by default in `assumptions`.
- **FR-30** Require explicit confirmation of missing values that materially affect results before export. For optics,
  this includes crystal cut, propagation direction, cladding, and fiber angle and
  mode size. For RF, it includes metal thickness and conductivity, and substrate
  permittivity and loss.
- **FR-31** Embed the resolved spec, assumptions, warnings and Max Layout version
  in the output.
- **FR-32** Write nothing if any step fails. Do not overwrite files unless asked.

### Physics and reporting (phase 3)

- **FR-33** Calculate starting points in code, not with the model. Before export, estimate pitch from the confirmed angle convention, wavelength,
  cladding and effective indices of etched and unetched sections. Record the
  index source and dispersion model. A 50% fill factor is a sweep seed.
  Phase matching alone cannot determine both pitch and fill factor.
  Verify the fiber mode size at 1310 nm separately from core diameter.
  Reject unsupported orientations or unmatched fibers. Add MMI self-imaging
  estimates with that family in phase 5.
- **FR-34** Define standard metrics for each family:

  | Family | Metrics |
  | --- | --- |
  | Grating and edge couplers | Coupling efficiency, reflection, 1 dB and 3 dB bandwidth |
  | MMI | Excess loss, imbalance, reflection |
  | Waveguides, bends, tapers | Transmission, reflection, mode purity |
  | Rings and racetracks | FSR, loaded Q, extinction ratio |
  | RF lines and transitions | S11, S21, impedance, RF index, loss |

- **FR-35** Report "not reached" or "not resolved" when the simulated range or
  sampling cannot support a metric.
- **FR-36** Until a metric is implemented, requesting it returns `unsupported`.

### Plain English (phase 4)

- **FR-37** Give the model only the schemas relevant to the request. There are
  about 1,650 parameters, too many for a small model's prompt.
- **FR-38** Ask about missing critical values, and refuse unsupported requests
  instead of substituting a similar component.
- **FR-39** Show the spec for approval before producing output.
- **FR-40** Test an untrained model on a fixed request set covering all groups
  before deciding whether to fine-tune.

- **FR-42** Separate design confirmation from execution approval. Show case
  count, resource request, license use and estimated cost or unknowns. Require
  explicit operator approval before any paid or licensed work, including
  validation runs and mode solves. A JSON field cannot grant approval.
  Reconfirm if the approved inputs or resource limits change.

### Command line

- **FR-41** Provide validate, layout and simulate commands with machine-readable
  output, zero exit status on success and non-zero on failure.

## 6. Non-functional requirements

- **NFR-1** Validation and generation need no window, display, network or Lumerical
  license.
- **NFR-2** The same spec and Max Layout version give the same geometry and
  simulation inputs.
- **NFR-3** Treat specs as untrusted. Never execute their text or insert it
  unescaped into generated code. Bound input size, nesting, dimensions and
  expanded case counts before allocation. Reject non-finite values, duplicate
  keys, arbitrary paths, executable expressions and launcher overrides.
- **NFR-4** Existing GUI exports and project files keep working.
- **NFR-5** Support Python 3.9 and later.

## 7. Constraints and risks

- **GUI-bound port logic (highest risk).** Automatic optical ports, sources and
  monitors are created by a main-window method
  (`automatic_simulation_companions`). It must move to a shared module without
  changing GUI exports. RF configuration is also assembled in a dialog.
- **Physics review.** Group C and D port rules and all metrics need approval from
  a photonics or RF engineer. Automated tests cannot establish that they are
  physically right.
- **Existing defect.** `sweepable_component_parameters` raises a `TypeError` for
  `Boolean geometry`, `RF test block`, `Photonic test block` and
  `Fiber-axis FDTD port`.
- **Execution environment.** Optical and RF notebooks use the private
  `lambda_remote` launcher, which is not in this repo, and need Lumerical.

## 8. Acceptance criteria

### Phase 1 — Validate without exporting

- Check the registry against all 78 definitions. Enable only the grating
  coupler and required automatic companions. Validate the reference dimensions,
  band, source, stack and sweep bounds. Distinguish incomplete drafts from
  exportable input. Test malicious and invalid input, unsupported kinds,
  fractional steps, overshoots, case limits and missing confirmations.
- Run the full existing and new test suite in CI. Keep licensed checks separate.

### Phase 2 — Prove the entire manual path

- Extract `automatic_simulation_companions` and dialog configuration into
  shared functions. Use `generate_lumerical_notebook` and
  `generate_lumerical_sweep_notebook` with the existing case expansion.
- Capture GUI reference exports before refactoring. Compare normalized inputs
  for a single design and all 25 ordered cases, including geometry, stack,
  material axes, fiber alignment, ports, monitors, source, mesh and band.
  Ignore only incidental paths, timestamps and runtime identifiers.
- After approval, run through the private launcher. Reopen a real saved FSP in
  Lumerical and inspect 400 nm film, 200 nm etch, 4 µm BOX, 1.2 µm guide,
  25 teeth, selected pitch and fill, material axes, excitation, TE receiver
  and wavelength settings against the approved spec. Smoke-test a small sweep
  with distinct cases and verify results map to the correct parameters.
  Record solver version, case, reviewer and evidence. Missing launcher or
  license access blocks this milestone. Notebook generation alone cannot pass.

### Phase 3 — Check calculations and measurements

- Compare the phase-matched seed with an engineer-reviewed calculation.
  Test the separate results reader against known spectra and a solved case.
- Rank successful cases by normalized TE0 coupling at 1310 nm, interpolating
  in linear power if needed. Report winning geometry, target and peak coupling
  in dB, reflected modal power relative to incident power at the confirmed
  port, and interpolated 1 dB and 3 dB crossings around the selected peak.
  Flag failed cases, unresolved peaks and missing crossings. Never infer
  reflection from one minus transmission. Add a measurement if the existing
  notebook lacks the required directional data.

### Phase 4 — Verify the prompt interface

- Before integration freeze engineer-reviewed prompts, expected fields, allowed
  tolerances, clarification questions and unsupported outcomes. Include the
  original grating request, mixed units, omitted cut, impossible etch and
  unsupported devices. Keep held-out cases separate from development prompts.
- Compare resolved specs and exporter inputs. Require all critical values to
  match or trigger clarification, zero silent substitutions and zero unauthorized
  runs. Agree on a success threshold before evaluation. Demonstrate one
  prompt through review, export and manual run with the results reader.

### Phase 5 — Expand coverage

See the [generic compiler roadmap](generic-compiler-roadmap.md) for phases 21–29, branch order and acceptance criteria.

For each family add schema rules, placement, metrics, GUI parity, prompt tests
and a reviewed solver case before enabling it. Edge couplers and rings need
new port rules. Start rings with a bus. Keep full-length MZIs behind size checks.
Extend layout and RF coverage per FR-11–28 and test every registry entry.

### Phase 6 — Decide whether to train

Compare small models with the phase 4 baseline on held-out correctness, latency
and cost. Skip training if targets are met. Otherwise try one mixed supervised
dataset and retest. Consider reinforcement learning only for remaining failures
with reliable automatic rewards.

### Phase 7 — Automate approved execution

Verify budget and license limits, cancellation, bounded retries, resume without
duplicate submissions and traceability from each result to the approved spec.
Test failures before enabling unattended runs.

## 9. Open questions

1. What are your standard crystal cut, propagation direction and top cladding?
2. What are your standard metal, metal thickness and RF substrate values?
3. Which edge coupler should be first in phase 5?
4. What is the largest simulation you would accept without an override?
5. When should multi-GPU sweeps be enabled after sequential validation?
6. Who will approve the port rules and metrics, and who will run the Lumerical
   checks?

## Appendix A. Component groups

**A. Optical, automatic ports (12):** Straight; Taper; S-bend; Euler bend; Grating coupler; GC-SOI; 1x2 MMI; MMI + Reference; Linear Slab Etch; Cascaded MMI\*; MZI + CPW modulator\*; MZI + segmented-electrode modulator\*

\* Over 1 mm long with default settings.

**B. RF, supported (7):** CPW; CPW open; CPW short; CPW bend; Tapered CPW; Symmetric CPW taper; Segmented electrode

**C. Optical, no automatic ports (21):** Ring; Elliptical ring; Racetrack; Euler racetrack; Euler racetrack + dual-slot lumped electrode; Ring + two feedlines; Ring + feedline; Racetrack + feedline; Racetrack + vertical feedline; Feedline; Exponential edge coupler; Linear edge coupler; Exponential edge coupler pair + feed; Linear edge coupler pair + feed; SLAB taper; Loopback mirror; Photonic crystal; MZI; MZI vertical GC; MZI + CPW module; MMI split-combine cascade

**D. RF, not yet supported (3):** comb_RF_IDE; modulator_RF2; modulator_RF2_bridge

**E. Test blocks (13):** Photonic test block; RF test block; Long MZI test block; Double-ring test block; Grating test block; Grating angle-taper test block; MMI + Reference test block; MMI split-combine test block; Vertical-GC MZI test block; Vertical-GC MZI + CPW test block; Vertical-GC MZI + segmented electrode test block; Straight-GC MZI + segmented RF bends test block; Straight-GC MZI + CPW RF bends test block

**F. Layout only (12):** Chip outline; 4-inch wafer outline; E-beam multipass; Square mark; Cross mark; Pointy cross mark; Cross + squares mark; Four-corner cross + squares marks; Vernier mark; Chip marker block; Text / Number; Boolean geometry

**G. Simulation objects (10):** FDTD port; Fiber-axis FDTD port; Fiber port; Fiber geometry; Gaussian source; Power monitor; Mode expansion monitor; Field profile monitor; RF mode port; RF power monitor
