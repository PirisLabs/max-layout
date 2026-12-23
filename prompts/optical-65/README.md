# Optical cases 51–65

These 15 build-only prompts extend [cases 01–50](../optical-50/).
Each prompt has a matching [reference JSON](expected/) with the same filename stem.
The references are draft engineering expectations pending independent review.

| IDs | Device | Port count |
|---|---|---|
| 51–53 | Cascaded MMI | 5 or 9 |
| 54–56 | Linear Slab Etch | 2 |
| 57–59 | MMI + Reference | 5 |
| 60–62 | MZI + CPW modulator | 2 optical |
| 63–65 | MZI + segmented-electrode modulator | 2 optical |

The modulator layouts retain electrode masks. The optical stack omits those
metal layers. These cases test optical inspection only. The existing full 3D
solve limit still applies. No case establishes modulation performance.

Run the extension from the optical worktree with the benchmark dependencies.

```sh
uv run --no-project --with openai --with jsonschema --with numpy \
  --with gdstk --with PySide6 --with matplotlib --with pytest \
  python scripts/benchmark_optical.py --suite new-15 --scripted \
  --repeat 1 --output /tmp/optical-05-scripted.jsonl
```

Use `--suite optical-65` for all cases or `--suite optical-50` for the original
set. Replace `--scripted` with `--live` to use the configured billable endpoint.
Each run needs a new output filename.

### [51-cascade-four.txt](51-cascade-four.txt)

Build a two-level cascaded MMI splitter with four outputs and no input or output gratings. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1260–1360 nm at 101 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [52-cascade-eight.txt](52-cascade-eight.txt)

Fan out one input into eight outputs using a three-level cascaded MMI. Omit all grating couplers. Set the interstage S-bend length to 350 µm. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1500–1600 nm at 201 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [53-cascade-body.txt](53-cascade-body.txt)

Use two levels of cascaded MMIs without gratings. Set each multimode body to 6.5 µm wide by 31 µm long. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1520–1580 nm at 121 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [54-slab-tip.txt](54-slab-tip.txt)

Prepare a Linear Slab Etch device with a 250 nm slab tip and a 350 nm rib tip. Set up optical FDTD on X-cut Linear Slab Etch TFLN with +Y propagation. Sample 1260–1360 nm at 101 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [55-slab-tapers.txt](55-slab-tapers.txt)

Build a Linear Slab Etch transition. Make the slab tip taper 120 µm long and the rib taper 75 µm long. Set up optical FDTD on X-cut Linear Slab Etch TFLN with +Y propagation. Sample 1500–1600 nm at 201 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [56-slab-rib.txt](56-slab-rib.txt)

For a Linear Slab Etch, use a 28 µm slab waveguide width and a 1.3 µm rib waveguide width. Set up optical FDTD on X-cut Linear Slab Etch TFLN with +Y propagation. Sample 1520–1580 nm at 121 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [57-reference-upper.txt](57-reference-upper.txt)

Build an MMI + Reference with the upper branch as reference, vertical reference displacement 220 µm and no gratings. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1260–1360 nm at 101 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [58-reference-lower.txt](58-reference-lower.txt)

Use an MMI + Reference without gratings. Select the lower reference branch and set the MMI body length to 30 µm. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1500–1600 nm at 201 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [59-reference-tapers.txt](59-reference-tapers.txt)

Build an MMI + Reference without gratings. Use 12 µm input tapers and 14 µm output tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1520–1580 nm at 121 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [60-cpw-length.txt](60-cpw-length.txt)

Prepare an MZI + CPW modulator with MZI length 10 mm. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1260–1360 nm at 101 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [61-cpw-gap.txt](61-cpw-gap.txt)

Build an MZI + CPW modulator with initial gap 6 µm and final gap 15 µm. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1500–1600 nm at 201 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [62-cpw-signal.txt](62-cpw-signal.txt)

Use an MZI + CPW modulator with signal width 125 µm and taper length 450 µm. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1520–1580 nm at 121 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [63-segmented-count.txt](63-segmented-count.txt)

Build an MZI + segmented-electrode modulator with 210 segments. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1260–1360 nm at 101 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [64-segmented-spacing.txt](64-segmented-spacing.txt)

Set the segment spacing on an MZI + segmented-electrode modulator to 3.5 µm. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1500–1600 nm at 201 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.

### [65-segmented-length.txt](65-segmented-length.txt)

Prepare an MZI + segmented-electrode modulator with a 13 mm MZI length and 240 segments. Inspect the optical waveguides only. Keep the electrode layout but exclude it from the optical stack. Omit edge coupler tapers. Set up optical FDTD on X-cut TFLN on SiO2 with +Y propagation. Sample 1520–1580 nm at 121 points. Use remaining application defaults. Generate a build-only Python driver for inspection without running a solve.
