# Checking model-generated Max Layout specifications

Run these commands from the repository root. Generation requires Python 3.9+
and the standard library. The validator uses jsonschema 4.18+ and loads
NumPy and gdstk when checking connected components.

```sh
python3 scripts/generate_schema.py
python3 scripts/generate_schema.py --check
python3 scripts/validate_spec.py design.json
```

The generator reads component definitions, shared simulation settings and RF
defaults. It does not install dependencies. The first command updates the
generated files. The second checks for missing, changed or stale schemas
without writing anything.

## Example input

This illustrative sweep uses explicit choices for the crystal cut and fiber
placement. Replace these with the engineer's confirmed values.

```json
{
  "spec_version": 1,
  "components": [{
    "id": "gc",
    "kind": "Grating coupler",
    "params": {
      "wg_width": 1.2, "pitch": 0.8, "N": 25, "fill_factor": 0.5,
      "angle_theta": 7, "fiber_offset": 5
    }
  }],
  "stack": {
    "preset": "TFLN on SiO2",
    "box_thickness_um": 4.0,
    "ln_thickness_um": 0.4,
    "etch_depth_um": 0.2
  },
  "wavelength": {
    "wavelength_start_um": 1.26,
    "wavelength_stop_um": 1.36,
    "frequency_points": 101
  },
  "simulation": {"domain": "optical", "target": "gc", "tfln_crystal_cut": "X", "propagation_direction": "+Y"},
  "sweep": [
    {"parameter": "pitch", "start": 0.76, "stop": 0.84, "step": 0.02},
    {"parameter": "fill_factor", "values": [0.4, 0.5, 0.6]}
  ],
  "report": ["coupling_efficiency_db", "bandwidth_1db", "bandwidth_3db", "fiber_mode_reflection"]
}
```

The example overrides the 5 µm BOX in the built-in preset without changing its
other layers. A plain preset name and an explicit bottom-to-top row array are
also supported. The resolver rejects overrides that do not match exactly one
layer. RF runs use `simulation.material_stack` and per-kind RF defaults.

For a nonzero LiNbO3 layer, specify the cut normal and a signed in-plane
crystal axis (`+X`, `-X`, `+Y`, `-Y`, `+Z`, or `-Z`). The direction must match the resolved orientation of the
target's local +X axis, including any rotation from a face-to-face connection.
The exporter uses these right-handed axis assignments.

| Cut | Layout +X | Layout +Y |
| --- | --- | --- |
| X | +Y | +Z |
| Y | +Z | +X |
| Z | +X | +Y |

The axis labels use crystal coordinates. Rotations of 180° reverse the sign.
A rotation between cardinal axes cannot be expressed by this field and is
rejected for active LN. The direction is a consistency check and never rotates
the solver tensor. All optical simulations require a wavelength band and a stack
with an active geometry layer.
The preset named `Custom / start empty` also accepts the alias `Custom`.

The optional `wavelength.target_wavelength_um` selects the wavelength for
index estimates and the nearest reporting sample. It may be anywhere in the
closed interval from `wavelength_start_um` to `wavelength_stop_um`. Omitting
it preserves the midpoint default. The source band remains unchanged.

## Model context

Use the narrowest relevant view for each request. Without arguments this
prints only names, descriptions and simulation status of visible components and objects.

| `simulation` | Meaning |
| --- | --- |
| `ready` | Max Layout has built-in simulation setup. |
| `needs_ports` | Add ports or monitors before simulating. |
| `unsupported` | No supported simulation. Use for layout only. |
| `setup_object` | A port, source or monitor used to set up a simulation. |

```sh
python3 scripts/model_context.py
python3 scripts/model_context.py --kind "Grating coupler" --stack "TFLN on SiO2" --section fdtd --section wavelength --section sweep
python3 scripts/model_context.py --kind "CPW bend" --rf-kind "CPW bend"
```

Keep the full bundle local for validation. Parameter descriptions and unit
codes are generated from `src/max_layout/parameter_metadata.py`. A value of
400 nm must be entered as 0.4 when the field uses `um`. Signed displacements
are marked with `x-signed`. No universal magnitude limit is assumed for them.
The BEAMER dose control does not specify a physical unit in the editor.

A test block names its source component. Its base parameters must match that
component. Provide one entry in `sweep_ranges` for each name in
`sweep_parameters`. Each entry accepts either a nonempty `values` list or
`start`, `stop` and a positive `step`. The Cartesian product is limited to
500 devices, separately from the 300-case Lumerical sweep limit.

## Interpreting the result

The bundle checks structure and individual fields. Use the validator for
cross-field checks. It selects the schema by kind and returns a JSON list of
issues with field paths and codes. Missing critical choices, unconfirmed
assumptions and nonempty `unresolved` lists block the checks. For example,
a draft can include `"unresolved": ["Which crystal cut should be used?"]`.
The `x-confirm-default` annotation flags defaults for review. All entries in
`assumptions` are pending. A `confirmed` field is rejected. Resolve outstanding
questions outside the generated JSON, write the reviewed values into their
actual fields and remove resolved entries. Passing the checker cannot authorize
GPU time or license use.

Use only metrics available for the selected device. RF mode and FDTD reports
have separate metric lists in `simulation_settings.REPORTS`. Grating coupler
and GC-SOI notebooks support the following measurements for single runs and sweeps.

- `coupling_efficiency_db` and `waveguide_total_transmission_db` use the input power monitor for normalization.
- `bandwidth_1db` and `bandwidth_3db` measure the continuous interval around
  peak coupling in nm. The analysis interpolates the nearest crossings in dB
  and marks the width unavailable if the wavelength span misses either crossing.
- `fiber_mode_reflection` measures the power fraction returned to the launched
  fiber mode using the [source port S result](https://optics.synopsys.com/hc/en-us/articles/360034382554-Ports-FDTD-Simulation-Object).
  It excludes other modes and requires fiber-port excitation. Missing S data
  leaves reflection unavailable. The NPZ includes the spectrum and the summary
  reports the fraction at the target wavelength.

Connection validation rejects dimensions above 100 mm and applies a shared
100,000-unit work budget before building geometry. The estimate includes point
counts, taper samples and comb fingers. These offline limits apply to connected
geometry and do not predict solver memory.

Exit status zero means the implemented checks passed. Nonblocking warnings flag
possible nm/µm mistakes in pitch, widths, gaps and etch depth, and selected
optical lengths of 1 mm or more. A `distant_port` warning flags an explicitly
positioned port more than three times the estimated device extent from its
origin, using a minimum extent of 100 µm. This catches gross displacement only.
An engineer still needs to check port overlap, alignment and physical accuracy.
Catalog descriptions remain draft pending engineering review. No solver runs
during validation.

## Headless design import

Call `max_layout.compiler.importer.import_spec(spec)` on a decoded specification.
It validates the input, resolves connected positions and rotations, and returns
native components, explicit simulation objects, an ID-to-UID map, the material
stack, target, requested reports and warnings. It does not create automatic
simulation objects or run a solver. Export adapters handle those steps.
Explicit parameters that conflict with builder-assigned layers or derived taper
point counts fail import. The offline geometry budget also applies to isolated
components.

## Export capability discovery

Each catalog entry separates application `capabilities` from standalone
`compiler` support. The agent can query both with `get_component_capabilities`.
An `offline_verified` adapter still checks the full revision, including parameter
overrides and material compatibility, before approval. Licensed project checks
are tracked separately. Unsupported simulations never fall back to layout export.

## Layout export

A validated specification without a simulation selects layout export.
The dispatcher rejects explicit simulation objects, optimization and sweeps.
Layout-only designs may combine components and attach named ports using
`connect.port` and `connect.to`. For example, the Euler bend uses `start`
and `end` while Straight uses `left` and `right`. See the
[connected example](../examples/connected_layout.json).

The compiler checks the native build in a temporary worker before approval.
It reads back the GDS, checks bounds to one grid step and compares the set of
layer/datatype pairs. The manifest describes the exported polygons after GDS
fracturing. The standalone script embeds the Max Layout Python sources and
uses installed NumPy and gdstk. The agent sends only artifact names back to
the model on a successful preflight.

Offline limits include a 90-second worker timeout and a 64 MiB GDS cap.
Linux applies a 2 GiB worker address-space cap. On macOS, the parent samples
resident memory and the worker checks peak use against 2 GiB. This is a
best-effort safeguard. Short spikes can exceed it and the worker check can be
delayed during native calls if the host blocks external memory queries.
Edge-coupler profile points have a separate aggregate budget of one million
samples, with a maximum of 100,000 per device. Input checks also constrain sampled
dimensions, counts, tolerances and photonic crystal grids. Boolean geometry
requires explicit polygon boundaries. The CLI refuses to overwrite an existing
destination. Running the standalone script again replaces its own
`generated_layout.gds` file.

The catalog test builds and reads back all 68 GDS kinds, using an explicit
triangle for Boolean geometry. A connected, rotated and mirrored layout is
also compared polygon by polygon against the native editor assembly and
the standalone script. These checks do not establish foundry design-rule
compliance, fabrication readiness or simulation accuracy.

### Review warnings

The agent flags a layout-only proposal when the request indicates simulation,
a frequency range or measurements. Explicit layout-only instructions suppress
this heuristic. The validator also warns when connected optical endpoints have
different known widths. This covers straight waveguides, tapers, Euler and S-bends,
grating waveguide ports, external 1x2 MMI ports and individual edge couplers.
Unknown endpoint widths and alignment snaps are skipped. Both warnings allow
approval after inspection.

The built zipapp includes the generated schemas. A script importing the
compiler from a relocated archive still needs the validation and geometry
dependencies installed in its Python environment.

## Native projects

The generator writes two independent schemas. The engineering input
[`spec.schema.json`](../schema/spec.schema.json) and its bundle describe the
data the agent can propose. The native output
[`project.schema.json`](../schema/project.schema.json) stays outside that bundle.
The compiler copies the resolved scene before assigning editor metadata, so
project edits cannot mutate the input spec or checked simulation data.

`python3 scripts/validate_spec.py --project project.json` checks the native
version, counters, transforms, component types and UID relationships. It
checks for duplicate UIDs, invalid next UID values, missing targets and
self-references. It allows editor-specific parameter and companion metadata.
Use the engineering validator on `design.json` for parameter and physics
checks. Changes to either file do not synchronize to the other file.

| Engineering spec | Native editor project |
|---|---|
| `spec_version` | `format: photonic-layout-native` and `version` |
| Optional string `id` | Generated numeric `uid` with `next_uid` on the project |
| `position` or `connect` | Resolved `x`, `y`, transforms and numeric attachment targets |
| Parameter overrides | Full parameter dictionaries and assigned layers |
| Optical target, stack and wavelength | Parent export settings, group and linked sources, ports and monitors |

The importer assigns UIDs and creates automatic companions from the same
scene used to compile the optical driver. Derived port mode and monitor
alignment properties belong to those generated records. The model does
not need to invent them. For optical simulations the project retains the requested
reports and direction as metadata and defaults the export dialog to build-only.
The JSON spec remains the authoritative input for recompilation.

Project conversion covers layout-only designs and the 12 single-device optical
simulations with automatic ports, including GC-SOI. It also covers
[explicit optical circuits, single RF targets and nominal experiment designs](../README.md#explicit-ports-rf-and-experiments).
Keep the engineering spec for experiment settings and recompilation. The agent's `--json-only` option skips compilation
and creates only `design.json`.
