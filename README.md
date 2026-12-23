# Max Layout

Photonic, RF, and mixed TFLN layout editor with parameterized components,
automated test blocks, E-beam write-field planning, and GDS export.

Version 1 (V1) · **Built by Ali Khalatpour — Piris Labs** · MIT licensed

---

## Quick start

### Windows — recommended one-click package

1. Download [`Max Layout Windows.zip`](https://github.com/PirisLabs/max-layout/raw/main/Max%20Layout%20Windows.zip).
2. Choose **Extract All** in File Explorer. Do not run it from inside the ZIP.
3. Double-click **Max Layout Windows.cmd** in the extracted folder.

The first launch finds a compatible 64-bit Python or installs Python 3.12,
creates a private Max Layout environment, installs `PySide6`, `numpy`, and
`gdstk`, and opens the editor. Later launches reuse that environment and
normally open immediately. No command line or separate dependency installation
is required.

### macOS / Linux

Download [`Max Layout.pyz`](https://github.com/PirisLabs/max-layout/raw/main/Max%20Layout.pyz),
then run it from the folder where you saved it:

```bash
python3 "Max Layout.pyz"
```

The cross-platform archive installs its three runtime packages automatically on
first launch. Python 3.9 or newer is required up front for this manual route.

More detail: [macOS](#macos-step-by-step) · [Windows](#windows-step-by-step) ·
[Troubleshooting](#troubleshooting) · [Building from source](#building-from-source)

---

## What file do I run?

On Windows, extract `Max Layout Windows.zip` and double-click
`Max Layout Windows.cmd`. On macOS or Linux, run `Max Layout.pyz` with Python.

The `.pyz` inside the Windows package is the same complete application archive:
component generators, menus, defaults, Boolean tools, lattice tools, and
GDS/project export code. The other small Windows files provide the first-run
installer and double-click entry points.

The readable source for that archive lives in `src/`. See
[Building from source](#building-from-source) if you want to modify the program.

`PySide6`, `numpy`, and `gdstk` contain operating-system-specific binary code,
so they are not embedded in the cross-platform `.pyz`. Max Layout installs them
for you on first run; the sections below give the manual command in case that
automatic step cannot reach the network or lacks permission.

## macOS step by step

1. Open **Terminal**.
2. Confirm Python is available:

```bash
python3 --version
```

3. Run Max Layout from the folder containing the file:

```bash
python3 "Max Layout.pyz"
```

Or give the full path, for example:

```bash
python3 "$HOME/Downloads/Max Layout.pyz"
```

If the file is stored elsewhere, drag `Max Layout.pyz` from Finder into the
Terminal after typing `python3 `; macOS will insert the correct path.

4. Only if the automatic dependency install fails, install the packages
   yourself and run again:

```bash
python3 -m pip install --user PySide6 numpy gdstk
```

## Windows step by step

1. Download [`Max Layout Windows.zip`](https://github.com/PirisLabs/max-layout/raw/main/Max%20Layout%20Windows.zip).
2. Right-click the downloaded ZIP and choose **Extract All**.
3. Open the extracted folder and double-click `Max Layout Windows.cmd`.
4. Keep the setup window open during the first launch. It closes the setup work
   after the editor has started; any error remains visible and points to its log.

Max Layout keeps its private Windows environment and setup logs under:

```text
%LOCALAPPDATA%\PirisLabs\MaxLayout
```

The launcher installs Python for the current Windows user if no compatible
64-bit version exists. Administrator rights are not normally required. If you
prefer the manual route, download `Max Layout.pyz` and run:

```powershell
py "Max Layout.pyz"
```

## Troubleshooting

**`py` or `python3` is not found**

- macOS: install a current Python release from
  [python.org](https://www.python.org/downloads/macos/).
- Windows: reinstall Python and enable **Add Python to PATH**, or use `python`
  instead of `py` in the commands above.

**The window does not appear, or PySide6 fails to import**

For a manual Windows `.pyz` launch, run
`py -m pip install PySide6 numpy gdstk`. On macOS, use the `python3` command
shown above. Then run Max Layout again.

**The Windows first-run setup stops**

Read the final message in the setup window, then open the newest log under
`%LOCALAPPDATA%\PirisLabs\MaxLayout\logs`. Make sure the complete ZIP was
extracted before double-clicking the launcher.

**Large layouts feel slow**

Raise the thread count at **Layout → Performance / CPU Threads…**, or set
`PHOTONIC_CPU_THREADS` before launching. See
[Environment variables](#environment-variables).

## Main capabilities

- Photonic, RF, and mixed TFLN layout components.
- Symmetric continuous-CPW and segmented-electrode MZI modulator blocks. Their
  shared interaction gap automatically controls the MZI arm separation, center
  electrode, RF bends, and both taper starts; both external taper ends share a
  second gap and both sides share one taper length/profile. Each RF bend has a
  configurable, symmetric 2 µm default longitudinal overlap with the center
  horizontal electrode. The front Properties controls provide mutually
  exclusive **Edge coupler** and **Grating coupler** checkboxes. The edge
  choice attaches one complete exponential or linear WG+SLAB edge coupler to
  each optical end, with independent left/right taper lengths, a configurable
  0.3 µm default facet width, and a unique numbered SLAB/L-marker pair for
  each end.
- MMI, MZI, grating coupler, ring, racetrack, CPW, and segmented-electrode tools.
  The RF library includes `comb_RF_IDE`, a CPW with a capacitive break in its
  signal trace and alternating interdigitated fingers packed from the top of
  the signal toward the bottom. Finger width, length, transverse gap, and IDE
  offset are editable; the CPW gap also sets finger-tip clearance to the
  opposing signal bus.
  The resonator library includes an **Euler racetrack** whose exposed
  `racetrack_length` is the complete round-trip centerline length and whose
  exposed `R_eff` sets the minimum centerline radius of each full-Euler bend.
  Feedline, ring+feedline, and racetrack+feedline components use a straight,
  one S-bend, coupling straight, and output straight by default, placing their
  two grating couplers on different transverse coordinates. An exposed
  **add output S bend** checkbox restores the second S-bend when a return to the
  original grating line is desired. A feedline JSON may specify
  `s_bend_radius` to derive the fifth-order S-bend length from an exact minimum
  centerline radius, and `pre_coupling_straight_length` to keep that bend away
  from the coupling region.
  The RF library also includes `modulator_RF2`: two separate parallel
  conductors with independently editable signal width, ground width, conductor
  gap, length, layer, and datatype. Its companion `modulator_RF2_bridge`
  contains two complete microstrip pairs, each with its own conductor gap. An
  editable separation spaces the two pairs, and a narrow centered bridge joins
  the adjacent inner conductors. The bridge terminates exactly at their facing
  edges, so the GDS polygons touch without an overlapping double-exposure area.
  Centered outer ground pads use the same x-length as the bridge. The upper
  pad attaches to the highest-y electrode and extends upward, while the lower
  pad attaches to the lowest-y electrode and extends downward, each by the
  editable `outer_gnd_pad_width`.
  The resonator library also includes an **Euler racetrack with dual-slot RF
  electrode** for lumped-electrode EO-comb layouts. It preserves the existing
  Euler-racetrack round-trip-length model and derives both electrode-gap
  centerlines from the actual optical straights. In **fit straight** mode the
  active electrode length is the straight length minus the same user-controlled
  clearance at both bends. Manual mode rejects electrodes that enter the Euler
  bends. Optical geometry is canonicalized to WG layer 1 and electrode geometry
  to RF layer 4. The paper-reference frequency and optical group index are
  informational and never silently resize an existing racetrack.
- One consolidated Photonic crystal component with selectable rectangle,
  ellipse, or hexagon slab; square or triangular hole lattice; circular or
  elliptical holes; crystal size; bulk or line-defect-waveguide mode; and
  positive hole-mask or negative Boolean-subtracted slab output.
- Boolean Union, Difference, Intersection, and XOR.
- Image-to-GDS vectorization for PNG, JPEG, BMP, and TIFF photographs or
  drawings, with physical output width, threshold, inversion, detail, and
  polygon-merging controls. The result is a normal editable GDS component.
  For ordinary photographs, start with **Photo edges — recommended**, detail
  192, edge strength 38, polygon merging enabled, and a 500 µm output width.
  Camera/EXIF rotation is applied automatically.
- Generic RF and photonic three-step test-block wizards: choose a library component and label settings, choose common or full parameters, then enter uniform Start/Stop/Step ranges or explicit nonuniform lists such as `500, 1000, 2000`. Each generated device receives visible parameter text such as `CP,Gap=3,Length=500`, anchored consistently from its true top-left corner using editable text height and X/Y offsets (20 µm default height). Length-like values define aligned columns, while every combination of gap, width, and other values defines aligned rows. Per-column widths, per-row heights, and label geometry preserve the requested edge spacing without a manual column-count setting.
- The initial CPW test-block scan uses signal widths `10, 11, 12, 13, 14, 15 µm` as six rows and lengths `500, 1000, 2000 µm` as three columns.
- Tapered CPW and symmetric CPW taper scans use `500, 1000, 2000 µm` as their initial taper-length columns.
- RF taper test blocks ask whether the center is plain CPW or a T electrode. Their generated sequence is probe CPW → input taper → center section → output taper → probe CPW. Probe CPW leads default to 100 µm; extra input/output transitions default to 0 µm. A taper-contained T electrode defaults to `inner_flat_length = 0 µm`, `end_flat_length = 0 µm`, and `transition_length = 0 µm`.
- A standalone T electrode defaults to `inner_flat_length = 0 µm`, `end_flat_length = 100 µm`, and `transition_length = 0 µm`. T-electrode GUI previews use an exact preview-only metal union instead of dropping dense polygons, so the canvas matches the exported GDS while remaining lighter to render.
- Three-step RF test-block wizard: choose an RF library component, select common
  or full physical parameters, enter numeric ranges or taper-profile values,
  and place the resulting scan with configurable edge-to-edge spacing.
- 4-inch (100 mm) wafer outline with the standard 32.5 mm primary flat.
- Test-block sweep tables let users select the major parameters and enter an
  inclusive start, stop, and step for each selected sweep before generation.
- Smart Sketch removes hand shake and fits each stroke to a clean standard
  component: Straight, S-bend, Euler bend, circular ring, elliptical ring, or
  triangle-to-grating-coupler. Multi-stroke drawings create multiple editable
  standard components rather than exporting noisy freehand paths.
- Persistent User modules created from right-clicked geometry.
- Port snapping, arrays, grouping, rotation, mirroring, ruler, layers, and labels.
- Right-click Lumerical notebook export for a component, the current selection,
  a complete group/module/array, or the entire layout. Exported notebooks embed
  polygon geometry directly, so no GDS sidecar is required.
- A dedicated **Ports & monitors** section in the left component library with
  movable standard FDTD ports, a separate Ansys tilted fiber core/cladding geometry group, power monitors, mode-expansion
  monitors, and field-profile monitors. Port data uses the
  Lumerical compact-model names `name`, `dir`, `loc`, `pos`, and `order`; port
  footprints are visible in the editor but are never written to GDS. Common
  waveguides, tapers, bends, and MMIs receive movable endpoint starter ports.
  A grating coupler also receives its waveguide port, separate fiber geometry,
  and fiber-axis FDTD port; every starter object remains editable/removable.
- Editable bottom-to-top TFLN, SOI, Al2O3, SiO2, silicon, and metal material
  stacks with a named exported cross-section, etch depth, and waveguide
  sidewall angle. Top cladding rows can be conformal so SiO2 fills etched gaps
  before covering the device. A zero thickness disables that material.
  Generated 3D FDTD notebooks use GPU execution by default.
- E-beam write-field creation and GDS, project JSON, FTEXT, and field export.
  New generic photonic test blocks contain device GDS only; add E-beam coverage
  after arranging the block. Complete field sets and individual fields can be
  moved or reordered without moving the covered device geometry.
- CPU thread control and optional OpenGL canvas acceleration.
- Exact canvas/GDS polygon parity by default, with cached component geometry
  and layer-batched rendering for repeated arrays. Exceptionally large legacy
  layouts can opt into the older display-only approximation with
  `MAX_LAYOUT_APPROXIMATE_PREVIEW=1`; exported GDS remains exact.
- Named fabrication layers 7 (`Wg_tip`), 8 (`SLAB`), and 9 (`RFbends`) in the layer panel and
  saved layer map. Modulator center electrodes remain on `RF` layer 4, while
  their symmetric bends and tapers are placed on `RFbends` layer 9.
- Native `SLAB taper` edge-coupler primitive on layer 8, with editable initial
  width, final width, length, point count, and exponential factor.
- Dedicated **Edge couplers** library category with **Exponential** and
  **Linear** variants, plus exponential and linear **pair + straight feed**
  components. A pair sandwiches an editable straight waveguide between two
  opposed complete edge couplers; `Feed_length` defaults to 2500 µm and its
  connecting straight remains on `WG` layer 1. In all variants the SLAB taper spans the complete
  `offset + top-WG taper length`, while the top tip/WG taper on `Wg_tip` layer 7
  begins at the offset and spans only its own taper length. The SLAB profile is
  exponential or linear according to the selected variant; the top WG remains
  linear. SLAB-only straight sections surround the unchanged taper design: a
  100 µm narrow-side section at the SLAB start width and a 10 µm wide-side
  section at the SLAB end width. Intuitive controls for all four lengths and
  all four endpoint widths are presented first in the Properties panel.
- Edge couplers are numbered deterministically by UID. Coupler 1 uses `SLAB 1`
  layer 12, coupler 2 uses `SLAB 2` layer 13, and the sequence continues with
  one SLAB layer per physical coupler. All 50 × 50 µm local squares share
  `L-markers` layer 11, matching the shared `Wg_tip` layer 7 organization. The
  local squares are centered at the top-WG start X coordinate and 100 µm above
  and below its centerline. BEAMER export creates
  one numbered SLAB FTEXT/GPF flow per coupler, and the CJOB records the exact
  transformed local coordinates, matching SLAB layer, shared L-marker layer, UID,
  local ID, and GPF filename.
- The main BEAMER FTEXT Extract node activates only `WG` layer 1, `Wg_tip`
  layer 7, `G-markers` layer 10, and shared `L-markers` layer 11. Numbered SLAB
  layers remain isolated in their own per-coupler FTEXT/GPF flows.
- Every chip frame automatically includes three 50 × 50 µm `Ebeam global marker`
  squares at 200 µm center spacing on shared `G-markers` layer 10 at each of
  its top, bottom, left, and right centers. The squares
  remain fully inside the frame and reposition symmetrically whenever the frame
  size, line width, marker size, or inside clearance changes. Their transformed
  centers are included alongside the LOCAL centers in CJOB XML metadata.
- A filled `Square mark` with `dicing_marker` enabled is forced onto shared
  `G-markers` layer 10. This supports frame dicing references of any requested size while
  keeping ordinary square alignment marks on the standard Marker layer.

## Lumerical simulation notebooks

Open **Ports & monitors** in the left component library, then double-click or
use **Add selected component** to place a waveguide FDTD port, a separate fiber
core/cladding geometry group, a standard Z-axis FDTD port through that fiber,
power monitor, mode-expansion monitor, or field-profile monitor. These objects
move and rotate like normal layout geometry and expose their position, span,
offset distance, mode, and fiber-port settings in the Properties panel.
X-normal objects appear as vertical lines in the top view, Y-normal objects as
horizontal lines, and Z-normal objects as top-view areas. Surface monitors use
explicit x/y/z spans with the normal-axis dimension set to zero.
They are saved in the project but omitted from every GDS export.

Right-click a component on the canvas or in the project tree and open
**Lumerical simulation** to export it. The first geometry choice includes the
clicked component together with the placed ports and monitors; selection,
group/module/array, component-only, and entire-layout choices remain available.
When a standalone port or monitor is right-clicked, the first choice instead
uses the nearest physical device plus all placed simulation objects. A
port/monitor-only choice remains available for setup inspection, but is clearly
marked as containing no device geometry.

Choose **Export simulation notebook** to select the geometry scope, GDS layers,
material stack, film thicknesses, etch depths, wavelengths, mesh, padding, and compute resource. The `.ipynb`
contains the geometry, the exact compact-model `PORTS_JSON` mapping, the lumapi
loader, 3D FDTD construction, verified `.fsp` saving, GPU discovery/system checks, and an
optional run cell (enabled by default for new exports). Every simulation export is
strictly 3D; there is no 2D solver option. Before solving, every generated notebook—including
waveguides, tapers, MMIs, coplanar waveguides, gratings, groups, and complete layouts—displays
an `XY` top view, `XZ` side view, and `YZ` end view built from the exact embedded polygons,
films, etch depths, and sidewall angles sent to Lumerical. The combined verification image is
also saved with the results.

Grating notebooks use the requested CPU-thread count while constructing
geometry and calculating embedded modes, then switch to GPU for the 3D solve
and back to CPU for analysis. The waveguide-mode target is calculated from the
actual dispersive core and adjacent dielectric indices at the band center; no
fixed SOI or TFLN effective index is imposed. Fiber ports calculate the first
three modes, identify the near-degenerate Gaussian/circular fiber pair, and
select the member polarized normal to the grating axis (including layout
rotation). The parent grating's single `angle_theta` value controls the fiber,
source, and passive measurement plane together. Both the inspection model and
the solved model are verified and downloaded into the project's `fsp` folder;
the solved FSP is fetched before optional response analysis can fail.

The component right-click menu also provides two independent parameter-sweep
exports. **Lumerical sweep…** keeps one persistent FDTD session on one GPU and
hot-swaps geometry sequentially. **Lumerical sweep-multithread…** builds one
nominal FSP, loads it into persistent workers on the selected pre-provisioned
A100 nodes, and assigns sweep points concurrently. The parallel notebook uses
unique worker folders, atomic shared checkpoints for resume, one simulation per
GPU, per-worker licence cleanup, and CPU-only result aggregation. The node count
remains selectable and defaults to eight A100 nodes, but production exports
intentionally allow only one independent Lumerical process per GPU. Multiple
processes on one GPU remain unavailable until model-memory and licence preflight
is implemented. Multi-node notebooks require a compatible private remote
execution environment; that confidential launcher and its credentials are not
distributed in this repository or the public Windows package.

**Lumerical optimization…** is a separate 3D alignment + shape-adjoint export. Its first
page selects continuous geometry and grating-alignment parameters by their exact project-JSON names,
hard minimum/maximum bounds, a center wavelength, and an optimization
bandwidth; its second page reuses the material-stack, FDTD-domain, mesh, and GPU
controls. The notebook uses the official GPU-aware `lumopt2` API when the
installed Lumerical release provides it, with the bundled legacy LumOpt
shape-adjoint API as a genuine-adjoint compatibility fallback. Selected
`angle_theta` and `fiber_offset` values are optimized first with bounded GPU
forward solves because they move the excitation/measurement basis; the fiber
core/cladding, source port, and passive fiber-power plane remain concentric and
change together. Their best alignment is then frozen for the true shape-adjoint
device-geometry stage. During the blocking GPU run, the notebook tails a
lightweight remote JSONL stream and redraws every completed alignment and
shape-adjoint iteration with its linear objective and complete selected JSON
parameter vector. Reporting never launches an extra solve. Grating-coupler
optimization targets fiber-to-waveguide coupling efficiency. Symmetric 1×2 MMI
optimization uses upper-branch fundamental-TE power divided by incident
input-mode power, with the physically balanced target of 0.5, then reports both
branches, total transmission, and imbalance for validation. Integer tooth
counts, `port_sep`, waveguide receivers, meshes, material identifiers, and other
topology controls remain fixed. The notebook saves
only the best FSP plus compact convergence, parameter-patch, and response
artifacts; it does not save an FSP for every iteration.

For a **1×2 MMI**, the simulation setup uses three access-waveguide FDTD ports
(input, upper output, and lower output) with one editable effective-index target
and the same local fundamental-TE selection rule. Before solving, the notebook
shows Ex and Ey for all three ports and reports their selected effective indices.
An input power monitor placed before the input taper provides the normalization.
The primary single-run and sweep graph is therefore upper-output/input,
lower-output/input, and total-output/input in linear power. A separate secondary
panel divides each branch by total transmitted output only to diagnose whether
the device is balanced around 50/50; it is not the transmission result. MMI sweep files use `MMI-...`
names, and the primary sweep objective is upper-branch power divided by measured
input power. A single-run MMI notebook additionally records the longitudinal
field plane and plots separate solved `|Ex|` and `|Ey|` maps on one common
magnitude scale; sequential and multi-GPU sweeps deliberately omit that large
field monitor and retain only their compact power spectra. The same
stack-layer mesh factors and mesh orders used by ordinary exports are preserved
by both MMI sweep exporters. New 1×2 MMI exports default to 3 µm of bottom SiO2,
the patterned TFLN cross-section, conformal top oxide, and Air, with no silicon
substrate row; existing custom stacks remain untouched.

For non-MMI TFLN devices, the default stack is 2 µm silicon, 5 µm SiO2 BOX, 400 nm TFLN with a
200 nm etch, 1 µm conformal SiO2 cladding, and 1 µm top Air. The export window
includes Air in the material list and two synchronized FDTD views shown side by
side. The left XZ view is the process-stack cross-section and controls X/Z; the
right XY view is an equal-scale top/GDS view of the selected polygons and
controls X/Y. Their common X-min/X-max update together when either view is
dragged. The same domain can be entered numerically as six exact bounds or as
X/Y/Z center and size. Corner/edge dragging resizes it and dragging inside the
red box moves its center. The cross-section cameras stay locked while those
boundaries move, so the fixed stack/device geometry no longer appears to resize;
**Fit both previews** explicitly reframes them when requested. Signed boundary
offsets allow any boundary to sit inside Air or another layer. Domain edits never
modify the physical polygon dimensions.
A **Show me a 3D version of the file I have built** button opens
an interactive pre-export view of the exact polygons, stack, ports, separate
fiber geometry, material-colored layer faces, a material-name legend, and the
FDTD wireframe. It supports orbit, pan, wheel zoom, and independent visibility
checkboxes for device geometry, ports, fiber, the FDTD box, and every individual
active material-stack layer. Materials are rendered as colored volumes between
their lower and upper planes, including slab faces and patterned sidewalls,
rather than as colored top planes only. Very thick first/last background layers are
cropped by the chosen domain and continue through the PML.

Every generated Lumerical notebook manages the complete remote licence
lifecycle: roam exactly three Shared-Web HPC Packs for a two-hour session,
build and run, save and fetch results, close FDTD, release the HPC packs, and
close the remote session. Remote build, solve, analysis, and save stages are
checked explicitly so a hidden remote traceback cannot become a misleading
missing-file message.

Every completed single run, sequential sweep, multi-GPU sweep, and adjoint
optimization also writes and fetches `summary.txt`. It records the exact source
JSON parameters while also presenting the major device values one per line.
Each report is divided into named Parameters, Material Stack and Mesh,
Simulation Settings, Sources/Ports/Monitors, and Results Summary sections.
Sweep summaries additionally include every axis/range, completed and failed
counts, separate peak-best and target-wavelength-best cases with their complete
parameters, and explicit FSP provenance. Adjoint summaries separate optimizer
FOM from the final best-design forward validation and record the optimizer,
bounds, derived editor patch, and retained artifact paths.
Grating-coupler exports use only standard waveguide and Z-axis FDTD ports,
with the Z-axis port passing through a separate 7° fiber geometry group. The
standard grating and GC-SOI property panels include **Grating tooth geometry**:
**curved** preserves the focusing arcs, while **rectangular** replaces the
curved face with a straight taper and makes every tooth span exactly the
taper-end width. Pitch, tooth count, uniform or apodized fill factors, terminal
extension, fiber alignment, and simulation ports remain unchanged when this
geometry choice is switched.
With either choice, the starter fiber axis is placed on the grating side using the editable **Fiber
offset (µm)** parameter (project JSON key `fiber_offset`). It is a signed
distance on the component's local X axis from the geometry-exact first flare
boundary to the fiber bottom center; local Y remains zero. The standard grating
default is 5 µm. **Angle theta (degrees)** (project JSON key `angle_theta`)
controls the complete fiber tilt; changing it updates the fiber core/cladding,
source port, passive fiber-power plane, rotation offset, and concentric plane
positions together. Both parameters are available in sequential and multi-GPU
sweeps (`TH` and `FO`) and in the optimization exporter.
The standalone grating straight lead defaults to 5 µm, and its waveguide FDTD
port defaults to 3 µm inward from the external lead end using the editable
**FDTD port offset from waveguide end (µm)** parameter.
The export centers the upward exit monitor near that port and records linear
fiber-to-waveguide coupling efficiency versus wavelength.
There is no synthetic “fiber port” object: the notebook creates the core/cladding
structure group and the standard FDTD port independently, matching the Ansys example. The
quarter-wavelength button is a convenient starting point, but manually typed or
dragged X/Y/Z bounds are honored exactly; export reports a clear validation error
if a source, port, or monitor would touch the chosen domain.

The notebook and standalone driver extend exposed automatic waveguide ends
through the absorbing boundary. The simulation uses the facet width and layer
of each patterned film, including waveguide ends beyond inset ports. The
default overlap is 1 µm beyond the final FDTD box. Adjust **Geometry overlap
beyond FDTD boundary** to change it. These continuations exist only in the
simulation. Connected grating routes and the Linear Slab Etch input fiber gap
are preserved. Exported cross-section rows use
Lumerical Layer Builder so
their sidewall angles are physical, rather than just notebook metadata.
New simulations default to a 1.25–1.35 µm wavelength sweep. Automatic starter
ports can be dragged independently in the top-view editor; doing so detaches
their automatic position without removing them from the component export group.
If a hand-placed or dragged port misses the waveguide on its inward side,
the editor warns and preserves the gap. Check both placement and direction.
This allows intentional free-space gaps at edge couplers. Automatic waveguide
ports and standalone compilation still require simulated material.
Material rows are ordered bottom-to-top; rows with a thickness of `0 µm` are
intentionally skipped. TFLN is created as a dispersive anisotropic sampled
material from the Zelmon/Moretti model with editable crystal cut and temperature.

## Optional AI assistant

Max Layout includes an optional assistant panel that can edit a layout or
propose source changes. It is off unless you supply an OpenAI API key, either in
the panel's password-masked field or through the `OPENAI_API_KEY` environment
variable. No key is stored in the program.

Be aware of what leaves your machine when you use it: layout mode sends your
current component list to the OpenAI API, and source mode sends the application
source. Source mode never overwrites your installation — it validates the
proposed edits, compiles them, and writes the changed files to a new timestamped
folder for you to review.

## Environment variables

| Variable | Effect |
| --- | --- |
| `PHOTONIC_CPU_THREADS` | Thread count for NumPy/BLAS geometry work and export workers. Defaults to 8, capped by CPU count. |
| `PHOTONIC_USE_GPU` | Set to `0`, `false`, `no`, or `off` to skip GPU backend detection. |
| `PHOTONIC_LAYOUT_USE_OPENGL` | Set to `1` to enable the OpenGL viewport when Qt supports it. |
| `OPENAI_API_KEY` | Key for the optional AI assistant. |
| `OPENAI_MODEL` | Overrides the assistant's default model. |

## Design specification tools

Use the source checkout to [check an engineering JSON specification](docs/schema-validation.md)
before creating a layout. These command-line tools run offline. They do not
submit jobs or turn a specification into a native project.

Every optical simulation needs a wavelength band and an active device film.
For active lithium niobate, specify the crystal cut and propagation direction.
Review unit and port-distance warnings before export. Grating notebooks can
report 1 dB and 3 dB bandwidth and the fraction of power reflected into the
launched fiber mode. See the [measurement definitions](docs/schema-validation.md).

Generate the schemas from Max Layout definitions, or check for drift without
writing files. Both commands use the Python standard library.

```bash
python3 scripts/generate_schema.py
python3 scripts/generate_schema.py --check
```

For model prompts, start with visible names, short descriptions and
simulation status. Request only the relevant component, preset and simulation sections in the next pass.

```bash
python3 scripts/model_context.py
python3 scripts/model_context.py --kind "Grating coupler" --stack "TFLN on SiO2" --section fdtd --section wavelength
python3 scripts/model_context.py --kind "CPW bend" --rf-kind "CPW bend"
```

Install the validation dependencies in your development environment, then
check a JSON file such as the [example grating sweep](docs/schema-validation.md#example-input).

```bash
python3 -m pip install "jsonschema>=4.18" numpy gdstk
python3 scripts/validate_spec.py design.json
```

A nonzero exit means the spec is blocked. Review the JSON `issues` and
`warnings` separately. The validator checks native port names, connection
cycles, solver compatibility and the crystal direction implied by placement.
For X-cut LN, an unrotated device follows crystal +Y. Rotating it 90° changes
that to +Z. The direction field cannot override the exporter's material axes.

## Building from source

`Max Layout.pyz` is built from the package in `src/`. Rebuild it with:

```bash
python3 build.py
```

That byte-compiles every module, writes `Max Layout.pyz` as a zipapp with
`src/__main__.py` as the entry point, and then rebuilds the
extract-and-double-click `Max Layout Windows.zip` so it always embeds the
current `.pyz`. Commit both files together. (Pass `--no-windows-bundle` to skip
the ZIP; it is also skipped when `-o` points somewhere other than the default.)

To rebuild only the Windows ZIP, for example after editing a file under
`windows/`:

```bash
python3 build_windows_bundle.py
```

The ZIP is written from an explicit public-file allowlist and contains Max
Layout and its Windows bootstrap files only.

To run straight from source without building:

```bash
python3 src
```

```text
src/
├── __main__.py                  launcher and headless worker modes
└── max_layout/
    ├── acceleration.py          CPU thread and GPU backend selection
    ├── bootstrap.py             runtime dependency installation
    ├── constants.py             layers, component kinds, default parameters
    ├── runtime.py               locating the running app for subprocesses
    ├── utils.py                 sweep and parsing helpers
    ├── modules_db.py            persistent user modules
    ├── parameter_metadata.py    shared units, limits and descriptions
    ├── simulation_settings.py   export defaults, crystal axes and sweep rules
    ├── params.py                parameter resizing rules
    ├── ports.py                 port positions and attachment solving
    ├── llm.py                   optional OpenAI assistant
    ├── backend/                 gdstk component library (GC, MMI, bends)
    ├── geometry/                transforms, shapes, Euler bends, RF tapers,
    │                            landmark point sets
    ├── gds/                     primitives, couplers, e-beam fields,
    │                            geometry construction, export
    └── ui/                      theme, graphics items, dialogs, main window
```

Modules are layered so imports only ever point downward — `constants` and
`backend` at the bottom, then `geometry`, `ports`, `gds`, and `ui` on top. There
are no import cycles.

## License

Max Layout is released under the MIT License; see the `LICENSE` file for the
exact terms. Use, modification, redistribution, and commercial use are all
permitted provided the copyright notice and permission notice are retained:

> Copyright (c) 2026 Ali Khalatpour — Piris Labs

The software is provided without warranty of any kind.

## Notes for contributors

Do not commit passwords, API keys, or fabrication credentials. Keep generated
fabrication output such as `.gds` mask files out of version control; the
repository's `.gitignore` already excludes them.

### Open an agent design in Max Layout

Compiled designs keep two separate JSON files. Choose the file by task.

| File | Use | Schema |
|---|---|---|
| `design.json` | Engineering input for agent edits and recompilation | [Engineering specification](schema/spec.schema.json) |
| `project.json` | Native Max Layout scene with UIDs and resolved geometry settings | [Editor project](schema/project.schema.json) |

Check the files independently from the repository root.

```bash
python3 scripts/validate_spec.py first-design/design.json
python3 scripts/validate_spec.py --project first-design/project.json
```

Choose **File → Open** and select **`project.json`** from a compiled output
directory. It contains the editable editor scene, numeric UIDs and linked objects.

Keep `design.json` as the input for the agent and compiler. The updated editor
can also import supported specs directly if its Python environment has
`jsonschema>=4.18`. Saving an imported spec prompts for a separate native
filename. Changes in the editor do not update the spec or the Python driver.

For an older output directory, create just the native project from the checkout
using the compiler environment and a new destination filename.

```bash
python3 scripts/compile_spec.py first-design/design.json --project first-design/project.json
```

Direct spec import follows the same [workflow limits](docs/schema-validation.md#native-projects)
as offline compilation. Native editor projects continue to open independently.

### Compile a connected layout to GDS

From a source checkout with NumPy, gdstk and jsonschema installed, try the
[connected layout](examples/connected_layout.json). No API key, GUI or
Lumerical installation is needed.

```bash
python3 scripts/compile_spec.py examples/connected_layout.json --output-dir bend-layout
```

Use a new directory for each export. The example connects a 200 µm straight
waveguide to the start of a 90° Euler bend. Both have a width of 1.2 µm.

| Output | Use |
|---|---|
| `design.json` | Edit dimensions, placements and connections here, then recompile |
| `project.json` | Open and edit the resolved scene in Max Layout |
| `layout.gds` | Open the flat TOP cell in a GDS viewer |
| `layout.py` | Rebuild as `generated_layout.gds` beside the script with NumPy and gdstk |
| `manifest.json` | Inspect resolved components, UIDs, bounding box, layers, polygon count and warnings |

For source alone, use `--output layout.py` with a fresh filename. Omit
`simulation` for a layout. A simulation request always goes through its
own support checks. See [export limits](docs/schema-validation.md#layout-export)
and the [compiler roadmap](docs/generic-compiler-roadmap.md).

### Compile one optical device without opening the GUI

With the validation dependencies above, compile the [single-device example](examples/tfln_grating_coupler.json)
from the repository root. Compilation uses no Lumerical licence.

```bash
python3 scripts/compile_spec.py examples/tfln_grating_coupler.json --output design.py
```

Review `INPUT_SPEC` and `SETTINGS` at the top of the generated file. Geometry
is embedded as finished polygons. Edit the JSON and recompile to change the
pitch, fill factor or any other geometry. The example uses a 4 µm BOX and
illustrative parameters for a 1310 nm design. Its pitch and fill factor have
not been optimized.

On a Lumerical machine with NumPy and importable `lumapi`, choose one command.
Building needs no GPU. Solving uses one unless you add `--cpu`. Each invocation makes
a new `design-*` directory in the working directory. Even building calculates
port modes and can consume a licence.

```bash
python3 design.py          # build and save fsp/inspection_design.fsp
python3 design.py --run    # build again, solve, save fsp/design.fsp and analyze
python3 design.py --run --cpu
```

Build-only execution defers `report`. Solving a grating writes `grating_analysis.npz`
and, when measurements were requested, `report.json`. The report uses the
sample nearest `wavelength.target_wavelength_um` (the band midpoint if omitted)
for efficiency and transmission
(dB) and returned fiber-mode power (fraction). Bandwidths are in nm.
Unavailable values are JSON null. See [measurement definitions](docs/schema-validation.md).

The standalone compiler supports these 12 single-device FDTD simulations with automatic ports.

| Device | Material preset |
|---|---|
| Straight, Taper, Euler bend, S-bend, Grating coupler | TFLN on SiO2 |
| Cascaded MMI, MMI + Reference, both MZI modulator variants | TFLN on SiO2 |
| 1x2 MMI | TFLN MMI (3 um SiO2) or TFLN on SiO2 |
| GC-SOI | SOI grating coupler (Ansys) |
| Linear Slab Etch | Linear Slab Etch TFLN |

To create the engineering spec, native project and standalone Python together, use a fresh directory.

```bash
python3 scripts/compile_spec.py examples/straight_fdtd.json --output-dir straight-build
python3 scripts/compile_spec.py examples/mmi_fdtd.json --output-dir mmi-build
```

The 1x2 MMI example disables the three attached gratings to reduce simulation
area. The editor default still includes them. Export warns when the drawn
bounding box reaches 10,000 µm² or either span reaches 1 mm. These are review
thresholds, not estimates of memory or solve time.

Cascaded MMI gets one input and one receiver per leaf (eight at three levels).
Without output gratings the receivers sit at the final splitter ends.
With gratings they sit at the fan-out connections. The editor refreshes older
automatic single-output setups when exporting the device.

Review omitted layers before solving. The default passive modulator stack omits
metal electrodes. Edge-coupler tapers on unmapped layers stop export when a
port misses simulated material. The compiler rejects in-plane waveguide ports that miss the X or Y axis
after rotation. Notebook export warns when the solver will snap a port to a nearby axis. These checks do not establish mode quality or reflection.

Install Matplotlib on the solver machine for 1x2 MMI analysis. Its solve writes
`mmi_analysis.npz` and reports requested output powers divided by input power
as fractions at the nearest wavelength sample. Available reports depend on the device and solver. Check domain size before
solving, especially for millimeter-scale modulators.

The compiler checks preset overrides, rejects incompatible settings, and
requires GC-SOI and Linear Slab Etch thicknesses to match their stacks.
### Explicit ports, RF and experiments

Compile into a fresh directory for each example. These commands work offline.

```bash
python3 scripts/compile_spec.py examples/ring_bus.json --output-dir ring
python3 scripts/compile_spec.py examples/cpw_fde.json --output-dir line
python3 scripts/compile_spec.py examples/grating_sweep.json --output-dir sweep
python3 scripts/compile_spec.py examples/grating_adjoint.json --output-dir adjoint
```

For Ring + feedline and linear or exponential edge couplers, name the
parent and endpoint for each FDTD port as in the ring example. Port 1
excites the guided mode. An explicit set replaces automatic ports. Connected
optical circuits support Straight, Taper, S-bend and Euler bend. Use
`connect` for internal joins and place ports only at exposed endpoints.
Power and field monitors are supported. Arbitrary source arrangements are
outside this adapter.

RF export accepts one target. Uniform CPW uses CPU MODE/FDE (`.lms`).
The six supported RF FDTD devices use GPU FDTD (`.fsp`). Specify both
frequency endpoints and, where needed, explicit RF planes or the
`component_endpoints` port strategy. Running the generated driver requires
a licensed installation. Its default is an inspection build. Use `--run`
only after reviewing the setup and resource requirements.

Requested results are deferred until a solve. Depending on the adapter,
`report.json` can include modal transmission and reflection, sampled ring
resonance, loaded Q and FSR, or RF impedance, index, attenuation and
S-parameters. For edge couplers request `rib_taper_transmission` (formerly
`edge_mode_transmission`). This measures guided power through the rib taper
only. The slab approach, facet and fiber mode are outside the measurement. Resolve ring dips with
a sufficiently fine spectral grid and check convergence before using Q.
Process memory figures cover the Python driver only.

Experiments add `workload.json` and `experiment.ipynb`. The standalone
`design.py` covers the nominal design only. The notebook uses the existing
private Lambda launcher and asks for separate execution approval. Inspect
the workload first. The example sweep has 11 pitches × 9 fill factors and
one winning-project replay, so `budget.max_runs` must allow 100 solves.
Use `budget.gpu_nodes` for parallel sweeps. LumOpt limits iterations and
may perform multiple solves per iteration. These limits apply per invocation.
Rerunning cells can incur additional costs.

### Checking numerical accuracy

Optical exports estimate travel time by summing the X and Y spans of each
component. This approximates path length and can miss folded paths within a
single component. The budget uses group index 2.5 (4.5 for GC-SOI), twice
the estimated transit time plus 2 ps and a 10 ps default floor. For rings,
allow at least the bus transit plus 64 estimated trips. An explicit compiler
time below the estimate is rejected. Notebook exports raise short limits
and warn. Check long routes and slow-light devices separately.

The [Lumerical solver status](https://optics.synopsys.com/hc/en-us/articles/52523416098835-Getting-Started-with-Lumerical-FDTD-for-Photonic-Integrated-Circuits-Part-1)
must indicate auto-shutoff (2) before extracting measurements. Reaching
the time limit (1), divergence or an unreadable status stops analysis.
Standalone FDTD drivers write `not_converged` to `report.json` on a failed
decay check. A failed sweep case cannot win. The check covers direct solves
and final adjoint validation. LumOpt manages its own internal iterations.

A positive mesh factor on a patterned layer is capped at 0.1, targeting
at least ten cells per shortest material wavelength. Zero retains automatic
meshing. Field decay alone does not establish grid accuracy. For a licensed
mesh comparison, first run a driver with requested measurements, then
provide that run's report to the same driver. Each command spends one solve.

```bash
python design.py --run
python design.py --run --refine-mesh --compare design-BASELINE/report.json --tolerance 0.001
```

Replace `design-BASELINE` with the printed output directory. Refinement
reduces positive layer steps by 25% and raises automatic accuracy one level
up to 8. The example tolerance is an absolute change of 0.001 for **each**
requested metric in its own units. Choose a suitable tolerance for the
measurement. The report includes each change and marks a failed comparison
as `not_converged`. A single-grid report shows `mesh_convergence=unchecked`.

### Ring Q and FSR

The material model has no propagation loss. A lossless single-bus ring
transmits all power at every wavelength, so a full-ring solve cannot show
a resonance dip. Q and FSR come from a coupler-only solve instead. Add a
`ring_model` block and its reports to the specification, as in the
[ring model example](examples/ring_model.json).

```json
"ring_model": {"group_index": 2.24, "loss_db_cm": 1.0, "resonance_nm": 1310.0},
"report": ["through_power", "coupled_power", "estimated_loaded_q", "estimated_fsr_nm"]
```

The three values above are illustrative. Supply measured or independently
simulated values for your waveguide. The prompt agent asks for them.
`scripts/compile_ring_model.py` adds the same block to an existing ring
specification from the command line.

The driver solves the bus and a local open arc. A flux monitor across the
arc measures coupled power directly. The driver combines this with the
calibration in an all-pass model and writes `ring_estimate.npz`. The
report gives `coupler_power_balance` (through plus coupled power) and
`estimated_loaded_q_lower`, the Q if all missing power is loss. Estimates
are withheld when the balance is off by more than 2%. The flux includes
every mode in the arc. Constant group index and loss are assumed, and the
calibration fixes the resonance wavelength.

Use one unrotated single-layer ring of radius at least 50 µm. In mesh
comparisons the Q change is a fraction and the FSR change is in nm.
`project.json` keeps the full ring for layout work.

### Optical cost limit

Each optical export estimates cells, time steps and GPU-hours at the time
limit, assuming 10 billion cell updates per second. Treat this as an order
of magnitude. The agent shows it before approval. Above 1000 GPU-hours the
compiler refuses reports, sweeps and optimization, and `design.py --run`
stops before opening Lumerical. Building the project for inspection still
works. Full rings and both MZI modulators exceed the limit. The desktop
editor shows the estimate as a warning and does not block. Change
`MAX_OPTICAL_GPU_HOURS` in `src/max_layout/lumerical.py` for your hardware.

RF metal extensions continue the signal and grounds beyond each access
boundary. Open and short loads retain their physical termination. The RF
stack uses transverse, vertical and longitudinal axes at zero rotation.
The exporter maps these into each solver frame, swapping transverse and
longitudinal axes for a quarter turn. Anisotropic rotations requiring
off-diagonal tensors are rejected. Review the estimated fine-region cell
count and Courant steps in the app or agent before approving 3D runs.
These estimates exclude extra cells from padding, PML and grid grading.

Grating sweeps and optimization bounds require both tooth and trench widths
of at least 100 nm across all combinations, including apodized teeth. A
single grating below this limit compiles with a `minimum_feature` warning.
This project default (`MIN_GRATING_FEATURE_UM`) is a screening threshold.
Check the actual fabrication process rules separately.

### Generate a design from a prompt with Piris

Run this optional interactive agent from a source checkout in an existing
Python environment. The desktop editor and offline compiler do not require
the OpenAI package or an API key.

```bash
python3 -m pip install "openai>=1.55,<3" "jsonschema>=4.18" numpy gdstk
export PIRIS_API_URL="https://api.pirislabs.io/v1"
export PIRIS_MODEL="z-ai/glm-5.3"
# Set PIRIS_API_KEY securely in the shell or through your secret manager.
python3 scripts/prompt_to_spec.py --prompt-file examples/tfln_grating_request.txt \
    --output-dir first-design --trace
```

The URL and model shown above are the defaults. The key is required.
Use only a trusted HTTPS base URL. The OpenAI SDK sends the API key to that
endpoint. The hosted model receives your prompt, optional existing design,
selected catalog and schema data, tool results, clarification answers and
requested edits. Use approved data only. Model calls can incur charges.

The model chooses its tools using Chat Completions with automatic tool choice.
It can discover components, inspect parameters and stacks, ask questions,
validate a proposed specification, check compiler compatibility and request
export. It cannot access arbitrary files, run Python, build an FSP or start a
licensed solve. Plain assistant text cannot produce a successful export.

With `--trace`, each `Agent → LLM` line summarizes what goes into that call.
After the first call, the agent sends the full history and tools again and
highlights the new results in the trace. Each `LLM → Agent` line explains a
tool the model chose. Several tools can be requested in a single call. The agent
sends draft errors back to the model automatically. A clear request goes directly
to one consolidated review. Type `details` at final
review to see the full JSON. At any prompt, Enter repeats the question,
`pause` saves an unapproved draft and `cancel` exits without saving.

Check the top of the review for a missing simulation or mismatched waveguide
widths. These warnings allow you to approve an intentional change or send a
correction with `n`. Review the full proposal, material layers, component defaults and warnings
against your original request. Validation cannot establish that an interpretation
is correct. Use `y` to approve the displayed draft locally, or `n` to send a
correction. Corrections invalidate the old checks. Only a new output directory
is accepted. With approval, layout requests create the five layout files
above. Supported optical and RF simulations create `design.json`, `project.json` and `design.py`.
Experiments also include the workload and notebook described above.

```bash
python3 scripts/prompt_to_spec.py --edit first-design/design.json \
    --prompt "Change etch depth to 180 nm. Keep everything else unchanged." \
    -o revised-design
python3 scripts/prompt_to_spec.py --prompt-file prompts/11-waveguide-bend.txt \
    -o straight-layout
```

### Ask a question without exporting a design

```bash
python3 scripts/prompt_to_spec.py --reference examples/connected_layout.json \
    --prompt "Which devices and connections are present?" --trace
```

Analysis prints a complete or partial answer to stdout. It requires no
output folder, terminal approval or solver. Supplying `-o` or `--verify`
does not force a design export. Design writes still require a new directory
and interactive approval.

### Compare projects and inspect geometry

```bash
python3 scripts/prompt_to_spec.py \
    --reference ~/Downloads/OBand_Comb_3.json \
    --reference ~/Downloads/OBand_Comb_2.json \
    --prompt "Compare racetrack and CPW lengths. Check generated layers 4, 5 and 9. List labels removed from B to A." \
    --trace
```

The agent can compare two or more references using the first as the baseline.
Specify the direction when asking what changed. The tools compare exact
values, distinguish defaults from declared settings and report unresolved
matches. Shared placements can support UID matching between related native
projects. Inspect the match method before relying on inferred identity.
Position and mirror comparisons are separate from component parameters.

Geometry inspections run in a bounded local worker, write temporary GDS
and read it back. Layer reports distinguish explicit primary layer assignments
from exported polygon counts. Boolean geometry preserves its saved layer and
datatype. Older exports may have moved Boolean shapes to waveguide layer 1,
datatype 0. Re-export affected projects and check the finished GDS before
fabrication. Other component kinds may use standard layer assignments. Polygon counts may change through GDS fracturing. Areas sum polygon
areas including overlaps. Matching extents and counts do not prove shapes
are identical. A failed build leaves occupancy unknown.

Path queries support straight waveguides, tapers, racetracks, straight and
tapered CPWs, symmetric CPW tapers, circular CPW bends, Euler bends, S-bends
and optical feedlines. Feedline results exclude grating couplers and distinguish
the longitudinal span from the integrated centerline. These tools report
geometric lengths in micrometers. Electrical length, optical delay and
arbitrary polygon centerlines require additional information.

Add `--report comparison.md` to save an analytical answer to a new Markdown
file. Local calculations populate evidence tables. Source fingerprints identify
the parsed input revisions, and evidence IDs identify session queries. Keep
reports private when source designs are sensitive.

The answer check recognizes English requests for supported path lengths,
labels, mask titles, E-beam fields and design differences. It fills missing
tables from the references. For supported inventory phrases it checks title
indices, E-beam object counts and grouped Boolean record counts, layers,
datatypes and UID ranges against the inspected references. Other numerical
claims can trigger one revision when budget allows. The checker can withhold
remaining unverified numerical lines. This
is a conservative heuristic. It can also withhold correct numbers. Check
qualitative statements, unsupported terminology and model recommendations
independently. Only an analytical response produces a report.

Run the synthetic regression cases with
`python -m pytest -q tests/test_analysis_benchmark.py`. They exercise omitted
measurements using a scripted model. See the
[engineering agent roadmap](docs/engineering-agent-roadmap.md).

### Create a design from references

Repeat `--reference` for each engineering `design.json` or native editor project (up to 16 MB per reference). Refer to the files
as A, B, C and so on in command order. Use one or more examples to create a
new design, borrowing just the parts you need.

```bash
python3 scripts/prompt_to_spec.py \
    --reference examples/tfln_grating_coupler.json \
    --reference examples/connected_layout.json \
    --reference examples/mmi_fdtd.json \
    --prompt "Layout only. Place A's grating at the origin. Use B's straight to connect its waveguide port to C's MMI input. Omit the bend and keep the MMI output gratings disabled." \
    --json-only --trace -o new-design
```

All references must pass local validation. The model receives small sets
directly. Above one third of the input budget, it can list references and
retrieve individual designs, components, stacks and simulation settings.
Only supply files authorized for the configured endpoint. The usual tool,
context and output limits still apply. Checkpoints contain all source designs.

Review the proposed `new-design/design.json` before saving. A label such as
`matches B1` means the value equals an explicit parameter on B's first
component. The match alone cannot establish intent or confirm a critical
value. Unused reference components are expected. Replace `--json-only` with
`--verify` to compile a supported design and check its editor project.

### Add components to an existing native mask

Use `--append-to` with the letter of the native project to preserve. For example,

```bash
python3 scripts/prompt_to_spec.py \
    --reference a.json --reference b.json --reference mask.json \
    --append-to C --prompt-file changes.txt --trace --verify -o revised-mask
```

Open **`revised-mask/mask.project.json`** for the combined mask. The compiler
generates the remaining files for the additions alone. Placement uses absolute
mask coordinates in micrometers. New attachments can reference other additions.
Existing geometry stays intact. Review alignment, layer assignments and clearance
in the editor. The append operation does not run design-rule checks or update
existing fabrication fields. It requires a layout export and cannot be used
with `--json-only`.

Native references expose scalar component parameters, placements, and selected
row and device metadata. Analysis tools can return selected packing values,
explicit write fields, order, offsets and coverage links. Raw polygon arrays
remain local. Supply explicit dimensions or a parametric reference for geometry
stored only as polygons. Native checks cover the project envelope and identity
links. The engineering validator checks newly proposed components. Checkpoints
include the original projects and are limited to 64 MB.

For a two-design combination with warnings about omitted components, keep
using `--combine`. Call the first input A
and the second B in your prompt. Both files are validated locally and sent to
the configured model. Use authorized designs only. Native Max Layout
`project.json` files are for the editor. Supply the corresponding `design.json`
files here.

```bash
python3 scripts/prompt_to_spec.py \
    --combine examples/straight_fdtd.json examples/connected_layout.json \
    --prompt "Layout only. Remove simulation settings. Connect the left end of B's straight to the right end of A. Keep B's Euler bend." \
    --json-only -o joined
```

Review the proposal before approving `joined/design.json`. Components are
labeled A1, A2, B1, B2 and so on in source order, even when both files use
the same IDs. Check placement, connections and any warnings about removed or
renamed components. The originals stay unchanged. A paused session saves
both inputs in its checkpoint. Replace `--json-only` with `--verify` for a
supported export including an editor-ready `joined/project.json`.

Use `--json-only` to save just the reviewed spec, including for simulation
workflows outside standalone compiler coverage.
The CLI permits 18 model calls and 25 tool calls by default. Reference sessions
(including resumed ones) allow 100 tool calls. Each tool in a batch counts
separately. Use `--max-tool-calls` and `--max-model-calls` to override these
limits. Resume restores inputs, answers and any proposed draft, then starts
a fresh model conversation. Each session permits three validation
repairs and three clarification or edit rounds. A draft missing only confirmations
does not spend a repair. Input is capped at 128,000 serialized UTF-8 bytes per
call, each tool response at 20,000 bytes and model output at 12,000 tokens per
call. See `--help` for overrides. Set `PIRIS_REASONING_EFFORT` to an effort
your endpoint supports, for example `high`. Leaving it unset uses the
provider default. The SDK can retry transient failures twice per model call.
Retries may incur extra cost.

A terminal is required for design review. State critical values explicitly, for
example `X-cut, propagation +Y, fiber angle 7 degrees, fiber offset -3 um`.
The agent asks the model for short exact quotes with units, then checks
them against your request and answers. The generated `x-evidence` rules select fields by solver,
active material and simulation target. Optical simulations with active lithium
niobate require crystal cut and propagation direction. Grating targets require
the beam angle and offset. GC-SOI also requires silicon thickness. RF simulations
require both frequency endpoints. Layout-only requests skip solver requirements.

Missing evidence and suspected ambiguity or conflicts go back to the model for
correction or clarification. A newer explicit answer can resolve an earlier
ambiguity. These language checks are heuristic. Check the sources in the table
before approving, especially when discussing earlier designs or alternatives.
Unchanged values may come from an existing input design. Application defaults
are summarized in the review and listed in `details`.

A single quoted geometry quantity that disagrees with the draft must be
corrected or clarified. Other unmatched or missing optional quotes appear
as local review warnings. Inspect
these before final approval. The model does not receive them as instructions
to change your design. Physical and schema errors still block export.
Type `details` for the full JSON and defaults. For an asymmetric wavelength
band, set the target separately, for example `target_wavelength_um: 1.31` for
a 1.25–1.35 µm band. The target must lie within the band.
The compiler runs offline before review and retains the checked files in
memory until approval.

If an API error or budget limit stops the session, the CLI prints a path to
an `unapproved-*.json` file beside the requested output directory. Treat this
as private data. It contains the request, latest draft, existing input design
if any, and clarification questions and answers. It excludes API credentials,
raw model history and approvals. Only resume files you trust. Resuming sends
the saved design context back to the model with fresh budgets and requires
new validation and review.

```bash
python3 scripts/prompt_to_spec.py --resume unapproved-EXAMPLE.json -o recovered-design
```

Run the offline agent checks from the source root with the agent dependencies,
pytest and PySide6 installed.

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_agent*.py
```

The reference request in `examples/tfln_grating_request.txt` is paired with
`examples/tfln_grating_coupler.json`. The evaluation replays scripted model
calls through the registry, including an SDK round trip with mocked HTTP.
It checks corrections, stale revisions, missing inputs, unsupported operations
and the generated artifacts. These tests measure orchestration behavior.
Actual model accuracy still needs evaluation with live responses.

### Verify a saved export before using Lumerical

Add `--verify` to a normal prompt run to check the files after approval and
before writing the output folder. This requires PySide6 and recompiles locally.
It does not send another model request or use a solver licence.

```bash
python3 -m pip install PySide6
python3 scripts/prompt_to_spec.py --prompt-file examples/tfln_grating_request.txt \
    --output-dir checked-design --trace --verify
```

For an existing output folder, run the independent check offline.

```bash
python3 scripts/verify_export.py checked-design
```

Open **project.json** in Max Layout. Use **design.json** for edits and
recompilation. For simulations, **design.py** is the standalone driver.
Its default action builds the inspection project on a licensed machine.
A solve requires `--run`. Layout-only designs use **layout.py**.
Use the separate notebook for sweeps and optimization. The check covers
the native project and Python driver only. The `--json-only` option skips
both outputs and cannot be combined with `--verify`.

The verifier recompiles the spec, compares the complete Python source and
native project with that fresh export, then opens, saves and reopens a
temporary project in the editor offscreen. It does not execute the supplied
Python or verify solver results. Changes to the compiler, environment or
exported files can cause a mismatch. Keep intentional edits and compile
into a new directory to compare versions.

### Pre-merge verification

Run the nine compiler fixtures without network access or a solver.

```bash
python3 scripts/evaluate_agent.py --scripted --output offline-results.jsonl
```

Scripted responses test the workflow. Licensed project creation and
measurement accuracy remain unscored. Cost is unknown when the provider
omits it. On an authorized Lumerical host, run the RF build and reopen
checks with `MAX_LAYOUT_LICENSED_BUILD=1 python3 -m pytest tests/test_milestone_c.py -k licensed`.

The opt-in benchmark sends 39 example requests to the configured model.
It stops before approval, records one JSON line per case and compares the
proposal with expected physical values or a requested clarification or
unsupported outcome. Each session can make multiple billable requests.
Only run with an authorized budget. Use `--limit 1` for an initial check.

```bash
python3 scripts/evaluate_agent.py --live --output piris-results.jsonl
```

For licensed validation, export the reference grating from the desktop app
and compile the matching JSON. On a single-CPU-row host, build and reopen
both inspection projects and verify that the CPU row remains active. With
approval for solves, run both the notebook and generated driver in CPU
mode, then repeat on a GPU host with GPU mode selected. Record Lumerical
version, resource rows before and after, project paths, geometry, materials,
ports, monitors, wavelength and measured spectra. Compare each mode with
the engineer's agreed tolerances. Keep this check separate from mock tests.
