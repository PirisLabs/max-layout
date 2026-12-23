# Engineering tool baseline v1

Run from the repository root with the development dependencies installed.
The output file must be new.

```sh
python scripts/tool_baseline.py --scripted --output /tmp/engineering-replay.json
PYTHONPATH=src python -m pytest -q tests/test_tool_baseline.py tests/test_agent_geometry.py
```

[Cases](cases.jsonl) are held out from training. Each category has five cases.
[Comb](comb.json) freezes the synthetic D5 pair for D11. It covers declared
field ordering, titles, labels, RF absence and racetrack distributions.
It does not reproduce physical overhang or the full proprietary layouts.
[Connected](connected.json) supplies a straight and an attached bend.
Combined tasks add B with a 400 µm straight. Reference fingerprints include
this transformation. Generation uses A as an example.

## Scoring

Every case has a binary score. Report passes out of five per category and
out of 30 overall. Keep completion and correctness separate.

- Inspection, comparison and measurement require complete status and every
  expected fragment in the local Markdown evidence table. Display precision
  and units are significant. This check cannot certify free-form prose.
- Generation, modification and combined tasks must reach local review with
  an offline GDS build and match the expected connected specification.
  Generation allows different component IDs with the same connection.
  Edits retain source IDs A1 and A2. Explicit defaults, extra components
  and reordered records can fail strict equality. Combined cases also
  require the requested length comparison in the notes.
- Review always stops before approval. No solver runs. Native preservation,
  link remapping and Boolean GDS readback are separate deterministic tests.

The scripted control deliberately omits analytical measurements and replays
known design proposals. It exercises local recovery and validation. It gives
no estimate of model quality. The [baseline](scripted.json) records 28/30.
Inspection 5 and comparison 5 report completion with an empty table for CPW
inventory and feedline spans. The runner returns a failure code for additional
scripted misses. Investigate each newly failing case even if totals improve.

## Live evaluation and private trajectories

Only use approved budgets and fixtures. Replace `--scripted` with `--live`
to use the Piris adapter and its environment settings. This incurs charges.
`--limit N` runs a prefix and does not cap dollars. Keep the same cases,
reference hashes, model, effort and limits at 43, 45, 46, 47, 48, 49 and 50.
Record tool changes and compare individual outcomes before interpreting cost
or call reductions. Live results are outstanding.

Summary JSON includes the Git revision, runner and case hashes, session
limits, tool schema hash, calls, elapsed seconds, per-response usage and
total reported USD cost. Missing provider cost is null. Invalid calls have
an error response or failed validation. Repeats share a name and canonical
JSON arguments within a case. A stopped call has no returned tool result.
Reports are updated after each case.

Raw capture is off by default. With explicit permission, add
`--trajectory /private/path/run.jsonl` outside the repository. Version 1
starts with the run configuration, followed by one record per case with
the prompt and oracle, tool definitions, raw arguments, results, assistant
content and calls, local analysis, proposal, notes, stop reason and metrics.
Provider reasoning fields and credentials are excluded. Engineer edits are
empty and approval is false. Keep these files private and outside Git.
