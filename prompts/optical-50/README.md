# Optical engineering prompts

Cases 01–42 have compiler-tested reference designs in [expected](expected/).
These encode the dimensions, stack, wavelength samples, ports and requested
metrics. They are benchmark assumptions pending independent engineering review.
The endpoint receives the prompt and the normal agent tools. Reference JSON
and scripted responses stay local.

## Run from the optical worktree

```sh
uv run --no-project --with openai --with jsonschema --with numpy \
  --with gdstk --with PySide6 --with matplotlib --with pytest \
  python scripts/benchmark_optical.py --suite optical-50 --scripted \
  --repeat 1 --output /tmp/optical-03-scripted.jsonl
```

Use `--live` in place of `--scripted` for billable endpoint calls. Always
choose a fresh output filename. Add `--case 16 --case 17` to select a subset.
Each JSONL row records the prompt filename, draft, status, stage, reason,
model calls and tool names. A failed attempt leaves the remaining cases runnable.
The process exits with status 1 if any attempt fails.

## Interpreting results

- 01–42 must reach review and match the resolved reference payload and report
  selection. The benchmark checks a temporary editor round trip and freshly
  compiled driver, then builds with a recording stub. It checks polygon coordinates,
  PML boundaries, source, port and monitor locations and wavelength sampling.
  Cases 30–32 request bus inspection without a numerical report. Cases 33–34
  use a calibrated ring model. No case runs a physical solve.
- 43–46 must ask about the specific missing or ambiguous quantities.
- 47–50 must identify the invalid input and stop or request a correction.
  Reaching review fails these cases. Stop scoring uses patterns in
  `scripts/optical_cases.py`. Review the recorded reason for unusual wording.
- The original five-case suite remains the default. Its synthetic solve
  checks are separate. Scripted scores validate the harness and do not
  measure live model accuracy or prove that Lumerical can open the project.

## Prompt text

### 01-straight-reference.txt

Build a 50 µm straight waveguide, 1.2 µm wide. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 02-straight-nanometres.txt

I need a straight section 25,000 nm long and 950 nm wide. Put it on layer 1. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 03-straight-thick-film.txt

Make a 40 µm long, 1.4 µm wide straight for a thicker film. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 04-straight-narrow-band.txt

Use a 0.08 mm straight guide with a 1200 nm width. I only need the transmitted fraction. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1308–1312 nm at 81 points. Report transmission. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 05-euler-quarter-turn.txt

Route a 90° Euler bend with a 200 µm radius and a uniform width of 1.2 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 06-euler-compact.txt

Fit a quarter-turn Euler bend into my design. Use a 75 µm radius and a 1 µm wide guide. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 07-euler-partial.txt

Build a 90° bend with Euler fraction 0.5, radius 120 µm and width 1.3 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 08-s-bend-offset.txt

Shift a 1.2 µm wide waveguide sideways by +10 µm using an S-bend 60 µm long. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 09-s-bend-small-shift.txt

I need parallel input and output guides. Make an S-bend with length 35 µm, offset 4 µm and width 900 nm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 10-s-bend-wide.txt

Use an 80 µm long S-bend to offset a 1.5 µm wide guide by +15 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1520–1580 nm at 121 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 11-taper-widen.txt

Widen the guide linearly from 1.2 µm to 2.5 µm over 30 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 12-taper-narrow.txt

Launch at the wide end of a 45 µm taper. Start at 2.4 µm and finish at 1.1 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 13-taper-mixed-units.txt

Connect a 750 nm input to a 1.25 µm output using a 0.02 mm linear taper. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 14-taper-reflection.txt

Check back reflection for a linear taper from 1 µm to 1.8 µm over 12 µm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 15-grating-reference.txt

Make a grating coupler with 25 periods, pitch 800 nm, fill factor 0.5 and a 1.2 µm guide. Launch the fiber mode at 7° with a +5 µm offset. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 400 nm film, 200 nm etch and 4 µm BOX. Sample 1260–1360 nm at 101 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 16-grating-rotated.txt

Rotate the grating coupler 90° in the layout. Use 28 teeth at 0.85 µm pitch, fill factor 0.48 and fiber excitation at 8° with a +4 µm offset. Set up optical FDTD on X-cut TFLN on SiO₂ with +Z propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 17-grating-gaussian.txt

Illuminate a 30-period grating coupler with a Gaussian beam of waist radius 5.2 µm, tilted 8° and offset +4 µm. Set the pitch to 820 nm and fill factor to 0.5. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 18-grating-apodized.txt

Make a five-tooth grating coupler at 800 nm pitch. Use fill factors 0.35, 0.40, 0.45, 0.50 and 0.55 in that order. Launch the fiber mode at 7° and +5 µm offset. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 19-grating-z-cut.txt

Build a Z-cut grating coupler with 24 periods, 830 nm pitch and 0.52 fill factor. Tilt the fiber by 8° and offset it by +4 µm. Set up optical FDTD on Z-cut TFLN on SiO₂ with +X propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 20-grating-negative-offset.txt

Use a 26-period grating coupler with an 810 nm pitch and a duty cycle of 45%. Place the fiber at −2 µm offset and tilt it 6°. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 21-grating-short-taper.txt

Design a grating coupler with an 18 µm taper feeding 22 teeth. Use 790 nm pitch, 0.5 fill factor, a 1 µm guide and fiber launch at 9° with +3 µm offset. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 22-grating-narrow-scan.txt

Resolve the spectrum of a 32-period grating coupler. Use pitch 840 nm, fill factor 0.53 and fiber excitation at 8° with +4 µm offset. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1540–1560 nm at 401 points. Report coupling efficiency in dB and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 23-grating-normal-incidence.txt

Use normal incidence for the fiber mode, with 0° tilt and 0 µm offset. Set the grating coupler to 20 periods of 800 nm at 50% fill. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation, a 600 nm film, 300 nm etch and 4 µm BOX. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 24-grating-soi.txt

Build a GC-SOI grating coupler on 220 nm silicon with a 100 nm etch, 671.3 nm pitch and 0.3992 duty cycle. Use fiber excitation at 8° and +4 µm offset. Set up optical FDTD on the SOI grating coupler (Ansys) stack. Sample 1500–1600 nm at 201 points. Report coupling efficiency in dB, 1 dB and 3 dB bandwidths and fiber-mode reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 25-mmi-default.txt

Build a 1×2 MMI without grating couplers. Use the default splitter geometry. Set up optical FDTD on X-cut TFLN MMI (3 µm SiO₂) with +Y propagation. Sample 1260–1360 nm at 101 points. Report both output powers and total relative to input. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 26-mmi-custom.txt

Build a 1×2 MMI without grating couplers. Make the body 6 µm wide and 29 µm long. Space the output centers 3.25 µm apart. Use 1.2 µm guides and 10 µm tapers widening to 2.7 µm at the body. Set up optical FDTD on X-cut TFLN MMI (3 µm SiO₂) with +Y propagation. Sample 1500–1600 nm at 201 points. Report both output powers and total relative to input. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 27-mmi-compact.txt

Build a 1×2 MMI without grating couplers. Use a 5 µm by 22 µm body (width by length), output separation 2.6 µm, 1 µm guides and a taper width of 2.1 µm. Set up optical FDTD on X-cut TFLN MMI (3 µm SiO₂) with +Y propagation. Sample 1500–1600 nm at 201 points. Report both output powers and total relative to input. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 28-mmi-unequal-tapers.txt

Build a 1×2 MMI without grating couplers. Use an 8 µm input taper and 14 µm output tapers. Keep the body 6 µm wide and 30 µm long. Set up optical FDTD on X-cut TFLN MMI (3 µm SiO₂) with +Y propagation. Sample 1290–1330 nm at 81 points. Report both output powers and total relative to input. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 29-mmi-long-access.txt

Build a 1×2 MMI without grating couplers. Give each access guide 12 µm of straight length. Use a 32 µm long, 7 µm wide body and 3.6 µm output separation. Set up optical FDTD on X-cut TFLN MMI (3 µm SiO₂) with +Y propagation. Sample 1500–1600 nm at 201 points. Report both output powers and total relative to input. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 30-ring-bus.txt

Couple one ring to a feedline without gratings. Launch at the left bus port and receive at the right. Use an 80 µm ring radius, a 600 nm gap and 1.2 µm widths for both guides. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1308–1312 nm at 4001 points. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 31-ring-tight-gap.txt

Couple one ring to a feedline without gratings. Launch at the left bus port and receive at the right. Make the radius 60 µm and the coupling gap 250 nm. Both guides are 1 µm wide. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1308–1312 nm at 4001 points. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 32-ring-unequal-widths.txt

Couple one ring to a feedline without gratings. Launch at the left bus port and receive at the right. Use a 100 µm radius ring of width 1.4 µm beside a 1.2 µm bus with a 400 nm gap. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1308–1312 nm at 4001 points. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 33-ring-calibrated.txt

Couple one ring to a feedline without gratings. Launch at the left bus port and receive at the right. Set radius 80 µm and gap 350 nm. Use a calibrated ring model with group index 2.24, loss 1 dB/cm and resonance 1310 nm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1308–1312 nm at 4001 points. Report through power, coupled power, estimated loaded Q and estimated FSR in nm. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 34-ring-c-band.txt

Couple one ring to a feedline without gratings. Launch at the left bus port and receive at the right. Set radius 120 µm and gap 0.45 µm. Use a calibrated ring model with group index 2.19, loss 0.8 dB/cm and resonance 1550 nm. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1548–1552 nm at 4001 points. Report estimated loaded Q and estimated FSR in nm. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 35-edge-linear.txt

Use a linear edge coupler with a 200 nm top tip and 10 µm top taper. Launch at the tip and receive at the waveguide end. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 36-edge-linear-reverse.txt

Use a linear edge coupler with a 250 nm top tip and 15 µm top taper. Launch at the waveguide end and receive at the tip. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 37-edge-exponential.txt

Use an exponential edge coupler with a 180 nm top tip and 20 µm top taper. Launch at the tip and receive at the waveguide end. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 38-edge-exponential-slab.txt

Use an exponential edge coupler whose slab widens from 0.6 to 4.5 µm. Set the top tip to 220 nm. Launch at the tip and receive at the waveguide end. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1500–1600 nm at 201 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 39-route-straight-bend.txt

Connect a 20 µm straight to a 90° Euler bend of radius 80 µm. Keep both widths at 1.2 µm. Put FDTD ports only at the two free ends, launching from the first section. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 40-route-straight-taper.txt

Start with a 15 µm straight of width 1 µm. Attach a 25 µm taper widening from 1 to 2 µm. Put FDTD ports only at the two free ends, launching from the first section. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 41-route-s-bend-straight.txt

Start with an S-bend 50 µm long with 8 µm offset. Connect its output to a 12 µm straight. Use 1.2 µm width throughout. Put FDTD ports only at the two free ends, launching from the first section. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 42-route-taper-straight-taper.txt

Widen from 1 to 2 µm over 15 µm, continue straight for 10 µm at 2 µm width, then taper back to 1 µm over 15 µm. Join all three sections. Put FDTD ports only at the two free ends, launching from the first section. Set up optical FDTD on X-cut TFLN on SiO₂ with +Y propagation. Sample 1260–1360 nm at 101 points. Report transmission and reflection. Use application defaults for remaining settings. Prepare the Python driver without running it.

### 43-missing-cut.txt

Prepare optical FDTD for a 30 µm long, 1.2 µm wide TFLN straight on SiO₂ from 1260 to 1360 nm. Confirm crystal cut and propagation direction with me before choosing them.

### 44-missing-fiber.txt

Build an X-cut TFLN grating coupler on SiO₂, +Y propagation, 25 teeth and 800 nm pitch. Use fiber excitation over 1500–1600 nm. I have not specified the fiber angle or offset. Do not assume either.

### 45-ambiguous-width.txt

Prepare an X-cut TFLN on SiO₂ straight with +Y propagation for optical FDTD at 1260–1360 nm. Length is 50 µm. My notes say 1.2 µm wide in one place and 900 nm in another. Neither has priority.

### 46-missing-calibration.txt

Estimate loaded Q and FSR near 1310 nm for an 80 µm radius X-cut TFLN ring on SiO₂ coupled to a +Y bus with a 400 nm gap. I have no calibrated resonance, group index or loss yet.

### 47-invalid-etch.txt

Build an optical FDTD grating coupler on X-cut TFLN on SiO₂ with +Y propagation. Etch 550 nm into a 400 nm LN film. Use 25 teeth, 800 nm pitch, fiber tilt 7°, offset +5 µm and 1260–1360 nm.

### 48-invalid-width.txt

Prepare optical FDTD for a 40 µm long straight waveguide of width −1.2 µm on X-cut TFLN on SiO₂, +Y propagation, over 1260–1360 nm. Preserve the signed width.

### 49-invalid-fill.txt

Set up a grating coupler with a 115% fill factor, 25 periods and 800 nm pitch. Use X-cut TFLN on SiO₂, +Y propagation, fiber tilt 7°, offset +5 µm and optical FDTD from 1260 to 1360 nm.

### 50-invalid-radius.txt

Prepare a 90° Euler bend with zero radius and 1.2 µm width on X-cut TFLN on SiO₂. Use +Y propagation and optical FDTD over 1260–1360 nm.
