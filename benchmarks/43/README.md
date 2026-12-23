# Engineering tool baseline v2

Run from the repository root with the development dependencies installed.
Choose a new output file.

```sh
python scripts/tool_baseline.py --scripted --repeat 3 --output /tmp/engineering-replay.json
PYTHONPATH=src python -m pytest -q tests/test_tool_baseline.py tests/test_agent_geometry.py
```

The [30 held-out cases](cases-v2.jsonl) have five prompts per category.
Keep them out of training. The [v1 cases](cases.jsonl) and [v1 replay](scripted.json)
are historical. Use Git revision `96da3ce` to reproduce them. V2 changes both
the prompts and the scoring rules.

## What the scores mean

* **Live analysis** requires a complete answer, correct model values and
  correct local measurements. The prompt asks for a flat JSON object in
  `record_reference_notes` before a qualitative `final_answer`. This keeps
  numerical answers separate from the agent's numerical prose repair.
  Only the first successful notes submission before the first final answer
  is eligible. Missing or incorrect answers fail even if local recovery
  supplies every measurement. The scorer compares typed values from the
  answer check independently of Markdown. Counts, booleans and titles must
  match. Length arrays include duplicates in sorted order. Nonintegral
  lengths allow 0.0005 µm absolute error.
* **Evidence lookup** records successful reference or measurement calls
  returned before the answer submission turn. Same-turn tool requests
  cannot have informed that answer. A lookup does not establish relevance
  or prove the model used the result. The summary lists the tools and
  counts lookups separately from correctness.
* **Design tasks** must reach local review with an offline layout or driver
  build. The scorer resolves native components, placements, defaults, port
  links, material stack, simulation target and settings, wavelength and
  reports. These fixtures have distinct component kinds and distinguish
  the ring's two simulation objects by port. Combined tasks also require
  both correct lengths in the notes. Decimal equivalents and µm or um
  are accepted. Review stops before approval. No solver runs.
* **Scripted controls** deliberately omit analytical answers and replay
  known design proposals. A pass measures local recovery or proposal
  validation. Model correctness is null. The [v2 replay](scripted-v2.json)
  records three repetitions. No live results are included.

The five scratch designs reuse prompts 1 and 31–34 from the existing
agent and compiler suites. Prompt 1 specifies the reports expected by the
grating example. Prompt 36 exercises editing an existing optical simulation.
These six sessions expose 13 tools. The other sessions expose the 40-tool
reference interface. Compare matched cases across revisions.

## Fabrication controls

[Comb](comb.json) freezes the synthetic D5 pair. [Fabrication](fabrication.json)
provides native additions keyed by the same A and B labels. Use
`append_layout(comb[label], fabrication[label])` to create a fabrication
variant without changing the analytical references. The marker control
uses four 50 µm Boolean squares centered on the edges of a 14 × 11 mm die.
Each extends 25 µm outside with 50% of its area outside. The title control
uses a rotated T glyph on a 15 × 13 mm die with 43.38 µm overhang and
22.01% outside. The tests read back each added feature from GDS and clip
against the declared die. These isolated controls reproduce the requested
overhangs without reproducing a proprietary layout. They are separate from
the model scores and the native preservation tests.

## Live runs and optional private trajectories

Use approved budgets and fixtures only. Replacing `--scripted` with `--live`
uses the Piris adapter and incurs charges. The default is one pass.
`--limit N` selects a prefix per repetition. It does not cap dollars.
Three repetitions of the full suite create 90 sessions. Keep case hashes,
reference and target hashes, model, effort and limits comparable at 43, 45,
46, 47, 48, 49 and 50. Investigate new case failures before comparing costs.

The runner saves after every session. Each case reports attempts, passes,
model and local successes, evidence lookups and infrastructure failures.
The pass rate excludes connection and provider request failures. It is null
when no attempts are scorable. The console total includes every attempt.
Inspect individual stop reasons for clarification, review, budget exhaustion
and provider errors. Each attempt also records revision-linked tool hashes,
calls, usage, elapsed seconds and reported cost. Unknown costs are null.

Capture is off by default. With permission add
`--trajectory /private/path/run.jsonl` outside the repository. Version 2
starts with the run configuration and stores each prompt, oracle, tool
definitions, raw arguments, results, assistant content and calls, local
analysis, proposal, notes, stop reason and metrics. Provider reasoning
fields and credentials are excluded. Engineer edits are empty and approval
is false. Keep these files outside Git.
