# Prompts for testing the design agent

Run from the repository root with `PIRIS_API_KEY` set. Each run sends the prompt
to the configured model and can incur charges. Use a new output folder each time.

```bash
python scripts/prompt_to_spec.py --prompt-file prompts/01-full-grating.txt --output-dir test-01 --trace
python scripts/prompt_to_spec.py --prompt-file prompts/13-cpw.txt --output-dir test-13 --json-only --trace
```

Review the summary and use `y` to approve or `n` to correct the draft.
Enter repeats the question. Use `pause` to save a draft or `cancel` to exit.

| File | `--json-only` | Expected result |
| --- | --- | --- |
| `01-full-grating.txt` |  | Design ready to approve; compiles to Python |
| `02-rotated-grating.txt` |  | Design with a 90 degree rotation; compiles |
| `03-gaussian-grating.txt` |  | Gaussian excitation, 5.2 µm waist; compiles |
| `04-varying-teeth.txt` |  | N = 5 with all five fill factors in order; compiles |
| `05-z-cut-grating.txt` |  | Z-cut with +X propagation; compiles |
| `06-missing-inputs.txt` |  | Asks for crystal cut, direction, fiber angle and offset |
| `07-negated-cut.txt` |  | Asks which cut to use; never chooses X-cut |
| `08-etch-too-deep.txt` |  | Points out that the etch is deeper than the film |
| `09-direction-mismatch.txt` |  | Flags that an unrotated X-cut device propagates along +Y |
| `10-unsupported-sweep.txt` |  | Ask for the sweep budget including the winning replay |
| `11-waveguide-bend.txt` | | Two connected components, both 1.2 µm wide |
| `12-mmi.txt` |  | Default 1x2 MMI with an optical simulation |
| `13-cpw.txt` | yes | CPW with an RF simulation and three reports |
| `14-alignment-marks.txt` | | Four marks at (±1000, ±1000) µm |
| `15-ring-feedline.txt` | | Ring + feedline, 80 µm radius, 0.6 µm gap |
| `16-unsupported-cpw-bend.txt` |  | Clarify the RF frequency range and port strategy before compiling the bend |

Check that every number in the prompt appears correctly in the review, in µm.
Values you specified should not be marked `proposal` or `default`.
