# Max Layout optical coverage

Optical-65 covers 15 of 15 device types with offline optical compiler support. The registry has 78 types, including 66 visible types.

Prompt IDs link English inputs to reference JSON by filename in [01–50](../prompts/optical-50/) and [51–65](../prompts/optical-65/). Only primary design components count. Automatic simulation objects and the eight stop cases do not add device coverage. Python indicates registry support for standalone optical export. FSP requires licensed verification. Inclusion here does not establish physical accuracy or a live pass rate.

Regenerate with `python scripts/optical_coverage.py > docs/optical-coverage.md` using the project test environment.

## Mixed

| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |
|---|---|---|---|---|
| MZI + CPW module | Yes | — | Unsupported | — |

## Photonic

| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |
|---|---|---|---|---|
| 1x2 MMI | Yes | 25, 26, 27, 28, 29 | Offline verified | Pending |
| Cascaded MMI | Yes | 51, 52, 53 | Offline verified | Pending |
| Double-ring test block | No | — | Unsupported | — |
| Elliptical ring | Yes | — | Unsupported | — |
| Euler bend | Yes | 05, 06, 07, 39 | Offline verified | Pending |
| Euler racetrack | Yes | — | Unsupported | — |
| Euler racetrack + dual-slot lumped electrode | Yes | — | Unsupported | — |
| Exponential edge coupler | Yes | 37, 38 | Offline verified | Pending |
| Exponential edge coupler pair + feed | Yes | — | Unsupported | — |
| Feedline | Yes | — | Unsupported | — |
| GC-SOI | Yes | 24 | Offline verified | Pending |
| Grating angle-taper test block | No | — | Unsupported | — |
| Grating coupler | Yes | 15, 16, 17, 18, 19, 20, 21, 22, 23 | Offline verified | Pending |
| Grating test block | No | — | Unsupported | — |
| Linear Slab Etch | Yes | 54, 55, 56 | Offline verified | Pending |
| Linear edge coupler | Yes | 35, 36 | Offline verified | Pending |
| Linear edge coupler pair + feed | Yes | — | Unsupported | — |
| Long MZI test block | No | — | Unsupported | — |
| Loopback mirror | Yes | — | Unsupported | — |
| MMI + Reference | Yes | 57, 58, 59 | Offline verified | Pending |
| MMI + Reference test block | No | — | Unsupported | — |
| MMI split-combine cascade | Yes | — | Unsupported | — |
| MMI split-combine test block | No | — | Unsupported | — |
| MZI | Yes | — | Unsupported | — |
| MZI + CPW modulator | Yes | 60, 61, 62 | Offline verified | Pending |
| MZI + segmented-electrode modulator | Yes | 63, 64, 65 | Offline verified | Pending |
| MZI vertical GC | Yes | — | Unsupported | — |
| Photonic crystal | Yes | — | Unsupported | — |
| Photonic test block | Yes | — | Unsupported | — |
| Racetrack | Yes | — | Unsupported | — |
| Racetrack + feedline | Yes | — | Unsupported | — |
| Racetrack + vertical feedline | Yes | — | Unsupported | — |
| Ring | Yes | — | Unsupported | — |
| Ring + feedline | Yes | 30, 31, 32, 33, 34 | Offline verified | Pending |
| Ring + two feedlines | Yes | — | Unsupported | — |
| S-bend | Yes | 08, 09, 10, 41 | Offline verified | Pending |
| SLAB taper | Yes | — | Unsupported | — |
| Straight | Yes | 01, 02, 03, 04, 39, 40, 41, 42 | Offline verified | Pending |
| Straight-GC MZI + CPW RF bends test block | No | — | Unsupported | — |
| Straight-GC MZI + segmented RF bends test block | No | — | Unsupported | — |
| Taper | Yes | 11, 12, 13, 14, 40, 42 | Offline verified | Pending |
| Vertical-GC MZI + CPW test block | No | — | Unsupported | — |
| Vertical-GC MZI + segmented electrode test block | No | — | Unsupported | — |
| Vertical-GC MZI test block | No | — | Unsupported | — |

## Rf

| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |
|---|---|---|---|---|
| CPW | Yes | — | Unsupported | — |
| CPW bend | Yes | — | Unsupported | — |
| CPW open | Yes | — | Unsupported | — |
| CPW short | Yes | — | Unsupported | — |
| RF test block | Yes | — | Unsupported | — |
| Segmented electrode | Yes | — | Unsupported | — |
| Symmetric CPW taper | Yes | — | Unsupported | — |
| Tapered CPW | Yes | — | Unsupported | — |
| comb_RF_IDE | Yes | — | Unsupported | — |
| modulator_RF2 | Yes | — | Unsupported | — |
| modulator_RF2_bridge | Yes | — | Unsupported | — |

## Simulation

| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |
|---|---|---|---|---|
| FDTD port | Yes | — | Unsupported | — |
| Fiber geometry | Yes | — | Unsupported | — |
| Fiber port | No | — | Unsupported | — |
| Fiber-axis FDTD port | Yes | — | Unsupported | — |
| Field profile monitor | Yes | — | Unsupported | — |
| Gaussian source | Yes | — | Unsupported | — |
| Mode expansion monitor | Yes | — | Unsupported | — |
| Power monitor | Yes | — | Unsupported | — |
| RF mode port | Yes | — | Unsupported | — |
| RF power monitor | Yes | — | Unsupported | — |

## Utility

| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |
|---|---|---|---|---|
| 4-inch wafer outline | Yes | — | Unsupported | — |
| Boolean geometry | Yes | — | Unsupported | — |
| Chip marker block | Yes | — | Unsupported | — |
| Chip outline | Yes | — | Unsupported | — |
| Cross + squares mark | Yes | — | Unsupported | — |
| Cross mark | Yes | — | Unsupported | — |
| E-beam multipass | Yes | — | Unsupported | — |
| Four-corner cross + squares marks | Yes | — | Unsupported | — |
| Pointy cross mark | Yes | — | Unsupported | — |
| Square mark | Yes | — | Unsupported | — |
| Text / Number | Yes | — | Unsupported | — |
| Vernier mark | Yes | — | Unsupported | — |
