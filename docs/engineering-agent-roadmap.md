# Max Layout engineering agent roadmap

**Resume here.** Branch 43 on `prompt-fsp/43-tool-baseline` has a
[version 3 runner](../benchmarks/43/README.md) at `cda3e7b`. All 90 scripted
controls passed. The full suite had 731 passes and four skips. The focused
run included two additional tests and passed all 118 checks. Both packages
were rebuilt and verified.

The latest GLM-5.3 high-effort live run at `5ec2dfb` passed 27/30. Replaying
those responses after the fixes retained all 27 and accepted the explicitly
named default ring ports, giving 28 strict passes. The CPW clarification
was appropriate but did not deliver a design. The E-beam tool now provides
a bulk summary and needs a fresh model decision. Use `--case comparison-2
--case generation-4 --case generation-5` for a targeted live check with an
authorized budget. Keep trajectories and detailed replays outside Git.
Branch 44, independent GDS export verification, is next.
Check Git status, branch tips and benchmark results before starting.
Update this paragraph after each branch with the completed commit, test
results, blockers and next step.
[Branch plan and acceptance checks](#branch-plan-after-d6) supersedes earlier
branch numbering. See the
[comparison CLI](../README.md#compare-projects-and-inspect-geometry).

This plan extends the existing [compiler roadmap](generic-compiler-roadmap.md)
and [specification requirements](simulation-spec-requirements.md). Keep the
[validation and export checks](schema-validation.md) for generated designs.

## Objective

Let engineers ask questions, compare layouts, request recommendations and
create or modify designs in the same conversation. A question can end with
a useful answer even when there is no new design to export.

Before milestone A the agent recorded comparison notes for design review. A comparison
that found no CPW could end in `report_unsupported`, hiding the successful
racetrack analysis. The first milestone gives analysis its own completion path.

| Request | Expected result |
|---|---|
| What components are in A? | Inventory by component kind |
| Compare racetrack and CPW lengths in A and B | Measurements, differences and missing data |
| What changed between these layouts? | Added, removed, modified and ambiguous records |
| Explain this modulator and suggest improvements | Explanation, recommendations and assumptions |
| Create a waveguide or change the gaps in A | Reviewed design and supported exports |
| Use geometry from A and materials from B | New design with traceable inputs |
| Compare A and B, then apply B's RF design to C | Report and reviewed changes, or a report and focused questions |
| Prepare an FDTD simulation | Validated project and build script where supported |

## Architecture

The model chooses tools according to the user's objective. Avoid a mandatory
classification call or keyword routing. Python owns calculations, resource
limits, evidence, validation, approval and file writes.

```mermaid
flowchart TD
    U[Prompt and optional references] --> O[Agent orchestrator]
    O --> M[LLM via Piris]
    M --> T{Choose a tool}
    T --> R[Inspect references]
    T --> A[Compare or measure]
    T --> Q[Ask for clarification]
    R --> E[Local results and evidence]
    A --> E
    E --> O
    Q --> O
    T --> F[Return analytical answer]
    T --> D[Propose design]
    D --> V[Validate and check requested export]
    V -->|Issues| O
    V -->|Passed| H[Local human review]
    H -->|Corrections| O
    H -->|Approved| X[Save artifacts and any accompanying analysis]
```

### Completion rules

- Use `final_answer` for an analytical result. Accept Markdown, a title,
  evidence IDs, limitations and a status of `complete` or `partial`.
  Analytical completion cannot approve a design or write design artifacts.
- A verified absence is a finding. If both designs lack a CPW, say that
  CPW length is inapplicable. If geometry exists but cannot be identified,
  report what was inspected and leave the length unknown.
- Use `request_clarification` when missing information prevents the next
  requested action. Preserve completed findings while waiting for answers.
- Keep `record_reference_notes` for analysis accompanying a design.
  Use `save_spec` or `compile_spec` only after the checks for that revision.
  Corrections invalidate prior checks and approvals.
- Reserve `report_unsupported` for genuinely unsupported operations. Return
  any completed analysis and identify the outstanding portion. Never claim
  a design was saved or a simulation ran without corresponding local evidence.
- Allow read-only questions without an output directory or interactive
  terminal. If a write or human decision becomes necessary, request the
  missing input or stop safely with the available report.

### Original tool groups before consolidation

| Group | Existing tools to retain | Proposed additions |
|---|---|---|
| Discovery | `list_references`, `get_reference_design`, `get_reference_component`, `find_reference_components`, `get_reference_stack`, `get_reference_simulation` | `summarize_reference`, `get_reference_metadata` |
| Comparison | Reference inventory and dimension counts | `compare_components`, `diff_references`, `summarize_parameters`, `compare_placements`, `compare_stacks`, `compare_simulations` |
| Geometry | Max Layout builders and gdstk | `inspect_layers`, `get_bounding_box`, `measure_geometry`, `measure_path_length`, `inspect_connections`, `inspect_polygon_groups`, `compare_geometry` |
| Design and compilation | Catalog, schema and material tools, `validate_spec`, `check_compiler_support`, `compile_spec`, `save_spec` | Reuse existing compiler and native mask append support |
| Communication | `request_clarification`, `record_reference_notes`, `report_unsupported` | `final_answer` |

## Comparison and measurement design

### Match components across projects

Project UIDs are local. Prefer explicit user mapping, then persistent identity
where available. Use matching UID and kind only when shared ancestry is
supported. Otherwise compare kind, position, orientation, mirroring and geometry.
Report ambiguity instead of forcing a match. Preserve the original reference,
UID and component index for each matched record.

Compare explicit parameters, effective defaults, placement, generated geometry
and editor metadata separately. Report units and any numerical tolerances.
An empty metadata field on one racetrack should not count as a geometry change.

A proposed tool call for two or more designs could look like this.

```json
{
  "name": "compare_components",
  "arguments": {
    "references": ["A", "B"],
    "kind": "Euler racetrack",
    "parameters": ["racetrack_length", "R_eff", "width"],
    "compare_positions": true
  }
}
```

Python should return counts by reference, matched and unmatched IDs, ambiguous
pairs, parameter distributions, placement differences and evidence IDs. Round
numbers for display only. Keep full precision for comparisons.

### Inspect generated geometry

Use the existing bounded geometry worker and GDS builders. Keep raw polygon
arrays local. Report declared layer names separately from actual polygon
occupancy, including datatype and the scope of the geometry examined.

Distinguish bounding-box extent, centerline length, optical path length and
electrical length. Only measure supported paths with a documented method.
A feedline span does not establish a CPW length. An RF layer name or E-beam
dose setting alone does not establish that electrodes exist. A failed geometry
build must never be reported as an empty layer.

### Evidence and reporting

Assign an ID to each deterministic result. Store the source reference and
revision, tool arguments, method, units, component or layer IDs, and result.
Generate numerical tables from those records. Validate that cited IDs exist
and support the reported values. Let the LLM explain implications, uncertainty
and engineering recommendations.

| Category | Example |
|---|---|
| Declared | Racetrack length in the component parameters |
| Calculated | Difference between two declared lengths |
| Measured | Bounds of generated polygons |
| Estimated | FSR with group index and assumptions stated |
| Recommended | Proposed taper length with rationale |
| Unavailable | Electrical length without a supported path or material model |

### Context and recovery

Keep originals, component and parameter indexes, placements, groups, arrays,
layer maps, approved metadata, material settings and geometry caches locally.
Send a compact inventory first. Prefer bulk queries and paginate detailed
results. Cache repeated queries by input revision, tool and arguments.
Summarize older results with evidence IDs as context fills.

Persist completed analysis and source versions in checkpoints. On resume,
verify sources and invalidate stale measurements. Never restore approval.
Preserve explicit tool, model, memory, time and context limits. Show actionable
feedback for failures and remaining budgets. Treat reference contents as
untrusted data and keep access restricted to user-supplied references.

## Acceptance example

> Compare Comb_3 and Comb_2 devices in terms of racetrack lengths and CPW lengths.

One possible sequence is to compare Euler racetracks, inspect layers 4, 5 and 9
in both generated layouts, inspect other differences and call `final_answer`.
The model may choose another sequence. Score the answer and supporting evidence.

| Finding | OBand_Comb_3 | OBand_Comb_2 |
|---|---:|---:|
| Euler racetracks | 16 | 16 |
| Short racetracks | 8 × 5,652.20 µm | 8 × 5,652.20 µm |
| Long racetracks | 8 × 6,782.63 µm | 8 × 6,782.63 µm |
| Effective bend radius | 100 µm | 100 µm |
| Waveguide width | 1.2 µm | 1.2 µm |
| Explicit CPW components | 0 | 0 |
| Generated polygons on designated layers 4, 5 and 9 | 0 | 0 |
| Chip outline | 14 × 11 mm | 15 × 13 mm |
| Explicit global marker squares in Boolean records | 36 | 24 |

The racetracks have matching placements and lengths. Neither design provides
a CPW length to compare. Report this as inapplicable, never as a zero-length
line. Comb_3 removes 16 label objects, eight RT_50 and eight RT_40, and
changes the title and E-beam configuration. Keep the requested comparison
first. No design approval, compilation or solver run is required.

Use synthetic or authorized fixtures for regression tests. The original
engineer-supplied files are outside the repository.

## Implementation milestones

Each branch builds on the previous one under `prompt-fsp/`.

| Milestone and branch | Work | Acceptance criterion |
|---|---|---|
| A · `34-agent-analysis-completion` | Add analytical completion, partial findings, CLI rendering and revised model instructions. | A comparison can finish without a design, interactive approval or output directory. Existing export gates still hold. |
| B · `35-reference-comparison` | Implement matching, bulk distributions, placement checks and field-level differences across multiple inputs. | Reproduce the racetrack comparison and identify all 16 removed labels. Flag ambiguous matches. |
| C · `36-geometry-inspection` | Add layer occupancy, polygon groups, bounding boxes and supported path measurements under worker limits. | Verify designated RF layers are empty in both examples. Distinguish unavailable geometry from empty geometry. |
| D · `37–41` | Store evidence, validate numerical claims and render Markdown tables and optional reports. | Every engineering measurement can be traced to a source or calculation. |
| D6 · `42-boolean-layer-fix` | Integrated upstream `a5ee72d` and added GDS readback regressions. | Both Comb projects retained Boolean layer/datatype assignments. 642 passed, 4 skipped. |

## Branch plan after D6

Stack each local branch on the previous completed branch under `prompt-fsp/`.
Branches 43–50 follow the agreed sequence. Numbers 51–53 are proposed for
the remaining original milestones. D11 runs throughout. Keep implementation
status separate from proposed work.

| Branch | Deliverable | Completion check |
|---|---|---|
| 43 · `tool-baseline` | Instrument the 40-tool reference and 13-tool scratch or baseline-edit sessions. Include 30 agent cases, D11 fabrication and preservation controls, and optional trajectories. | Freeze inputs, scoring and configuration. Save a versioned baseline. Identify any live runs still outstanding. |
| 44 · `export-verification` | D7. Independently compare saved project intent with finished GDS readback. Wire checks into editor and compiler exports and provide a standalone verifier. | Detect missing or misplaced geometry, datatype changes and Boolean RF shapes. Verify approved exceptions, malformed files and unavailable measurements. |
| 45 · `chip-boundary-checks` | D8. Intersect geometry with actual die boundaries. Report affected IDs, maximum overhang and area outside. | Warn without blocking. Cover contained, rotated, partially outside and fully outside cases. Defer clearance limits until supplied by an engineer. |
| 46 · `reference-tool-consolidation` | Introduce a Python-owned working draft and replace reference operations with `find`, `compare`, `measure`, `copy`. | Verify copy fidelity, connection remapping and metadata preservation. Compare agent results with 43 and 45. |
| 47 · `design-tool-consolidation` | Replace discovery and design operations with `lookup`, `update_design`, `export_design`. Support targeted edits. | Verify rollback, stale revisions, human approval and unchanged unrelated geometry. Compare with 43 and 46. |
| 48 · `ebeam-verification` | D9. Check active fields, coverage gaps, overlaps, starting fields and writing order. Locate geometric waveguide crossings of field edges. | Distinguish device, marker and title fields. Test equal coverage with different order. Predict no physical stitching error without calibration. |
| 49 · `agent-tool-interface` | Add `check_layout` to retrieve D7–D9 results. Consolidate completion into `final_answer` and `request_clarification`. | Verify the ten-tool interface and compare against 43 and each consolidation checkpoint, including 48. |
| 50 · `engineering-reporting` | D10. Consolidate evidence, reporting and completion semantics. | Score numerical accuracy, omissions, unsupported limitations and concise output against 49 and baseline. |
| 51 · `context-management` | E. Cache and paginate queries, summarize history and restore evidence only for unchanged inputs. | Large-mask runs stay within budgets. Resume never restores approval. |
| 52 · `combined-workflows` | F. Carry findings through comparison, synthesis, corrections and native export. | Compare A and B, adapt C and deliver a report plus an approved project. Verify editor round trip and unchanged geometry. |
| 53 · `analysis-evaluation` | G. Run the expanded 80-prompt benchmark below on existing models, including smaller candidates. | Publish reproducible per-category results, cost and failure analysis. Decide whether training is justified. |

### Verification and D11

Build D7–D9 in the core verification package. Exports run applicable checks
automatically. Editor, CLI and agent consume the same structured findings.
Expose no individual model tools for each new rule. Include input revision,
check scope, measured values, affected components, severity and limitations.
Invalidate stale results after edits.

Read the final GDS independently of exporter layer assignment code. Preserve
Boolean layer and datatype. Use a versioned, engineer-reviewed policy for
intentional canonical assignments. Flag unrecognized changes for review.
Confirmed missing geometry or unintended reassignment fails verified export.
Distinguish failed checks from empty layers. Compare geometry with grid
precision, fracturing and overlaps in mind. Counts alone cannot prove parity.
Never report CPW absence when RF polygons remain unidentified.

Start D11 with synthetic equivalents of the Comb designs. Add cases with each
branch. Comb_3 markers extend 25 µm beyond the die with 50% outside. Comb_2
title overhang is about 43.38 µm with 22.01% outside. Device field positions
match across 16 devices. Comb_3 starts in racetrack fields and Comb_2 starts
in feedline fields. Keep proprietary originals and trajectories outside Git.

### Interface and reporting rules

Remove superseded model-facing definitions in the branch that replaces them.
Retain useful internal functions and benchmark previous versions via Git.
Aim for three or four simple inputs per tool, bounded batch operations and
no unrestricted execution. The ten tools are the four in 46, three in 47
and three in 49. Only expose applicable tools.

Keep originals immutable. Copy into memory, retain unknown native fields,
remap identities and links, and surface ambiguous selections. Successful
edits advance the revision and produce a diff. Failed edits leave the prior
draft intact. Checkpoint draft and provenance. Export only the exact locally
reviewed revision. Every subsequent change invalidates approval.

D10 includes canonical metric IDs, deduplication, side-by-side tables,
verified numerical placeholders, correct completion status, concise and
detailed views, and limitations generated from verification results.
Distinguish measured, declared, estimated, confirmed absent, unavailable and
conflicting values. Confirmed absence can complete a comparison.

### Evaluation gates and training

Use five cases each for inspection, comparison, measurement, generation,
modification and combined tasks in branch 43. Keep deterministic fabrication
and preservation tests separate from model scoring. Record model, effort,
revision, prompts, reference fingerprints, tool definitions, arguments,
invalid and repeated calls, usage, latency, cost, correctness and completion.
Repeat at branches 45, 46, 47, 48, 49 and 50 under comparable settings.
Compare case-level outcomes using the [branch 43 evaluation procedure](../benchmarks/43/README.md).
Keep scripted recovery scores separate from live model accuracy.
For live evaluation score structured model answers before local repair,
record evidence lookups and compare resolved designs. Report pass rates
per case and count infrastructure failures separately. Investigate
correctness regressions before proceeding. Fewer calls alone do not qualify.
Use authorized examples and budgets for billable runs. Collect only approved
trajectories, separating model answers, automated corrections, engineer edits
and verified outcomes. Keep held-out evaluation cases out of training.

### Milestone D implementation

| Branch under `prompt-fsp/` | Scope |
|---|---|
| `37-reference-inspection` | D1. Selected nested fields, titles, grouped counts and coverage roles |
| `38-engineering-measurements` | D2. Geometric path integration, component footprints and active write fields |
| `39-analysis-evidence` | D3. Evidence IDs, input fingerprints, deterministic tables and Markdown |
| `40-answer-verification` | D4. Supported topic checks, omitted measurements and numerical prose repair |
| `41-analysis-regression` | D5. Synthetic offline benchmark with expected measurement values |

The verifier is scoped to recognized measurement topics. It does not certify
arbitrary prose or recommendations. The [offline cases](../examples/analysis_benchmark.jsonl)
are separate from the planned live benchmark.

### Original proposed repository layout

Keep calculations independent of model calls so tests and future interfaces
can reuse them. Integrate through the existing agent registry and CLI.

```text
src/max_layout/agent/
    orchestrator.py
    session.py
    tools.py
    references.py
    evidence.py
    analysis/
        __init__.py
        inventory.py
        comparison.py
        matching.py
        geometry.py
        measurements.py
        evidence.py
        tools.py
        reporting.py
scripts/prompt_to_spec.py
tests/
    test_agent_analysis.py
    test_agent_comparison.py
    test_agent_geometry.py
    test_agent_reporting.py
    test_agent_session.py
    test_agent_cli.py
examples/analysis_benchmark.jsonl
```

## Evaluation and post-training

Build fixtures and expected answers alongside each milestone. Run deterministic
unit and integration tests in CI. Keep scripted orchestration tests distinct
from live Piris model evaluation. Use authorized data for external calls.

| Benchmark category | Prompts |
|---|---:|
| Component inspection | 10 |
| Parameter comparison | 15 |
| Geometry measurement | 10 |
| Missing and ambiguous information | 10 |
| Engineering recommendations | 10 |
| Design generation | 10 |
| Combined analysis and modification | 15 |
| **Total** | **80** |

Track numerical accuracy, component identification, unsupported claims,
workflow selection, completion rate, tool calls, token use and editor
round-trip success. Include negative cases for nonexistent components,
reused UIDs, conflicting evidence, truncated tool results and attempted
approval bypasses.

Establish an untrained model baseline first. Consider post-training only for
persistent measured weaknesses. Deterministic checks can score tool selection,
parameter extraction, numerical accuracy, geometry preservation and valid
outputs. Keep evaluation cases separate from training examples.
