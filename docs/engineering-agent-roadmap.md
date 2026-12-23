# Max Layout engineering agent roadmap

**Status** — Milestones A through D are implemented on branches 34–41
above `prompt-fsp/33-two-device-input`. Offline tests cover tool behavior
and scripted sessions. Live model selection and answer quality remain
unverified. Milestones E through G are planned. See the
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

### Tool groups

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
| E · `42-context-management` | Cache and paginate queries, summarize history, preserve evidence on resume and improve diagnostics. | Large-mask comparisons fit configured budgets on the evaluation set. Recovery reuses valid findings. |
| F · `43-combined-workflows` | Carry findings through design adaptation, review and native mask export. | Compare A and B, adapt C, review changes and deliver both report and approved artifacts without losing original geometry. |
| G · `44-analysis-evaluation` | Add regression fixtures, scripted tests and a scored live-model benchmark. | Publish per-category results, costs, failures and reproducible evaluation settings. |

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

### Proposed repository layout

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
