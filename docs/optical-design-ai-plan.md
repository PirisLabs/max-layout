# Optical design AI: agent, RAG and post-training plan

Draft 1 · 2026-12-23 · For decision. Not an implementation.

**Ask.** Given a prompt, design an integrated-optics device and simulate it in
Lumerical, then iterate to a checked result. The options on the table are an
LLM agent, retrieval (RAG) and a post-trained model.

**Position.** Build the solver-in-the-loop agent first, because Max Layout
already has most of it. Add a small, curated RAG second, judged by its effect
on the benchmark. Post-train last, and only if a go/no-go gate shows a gap that
prompting and retrieval cannot close. Lumerical stays the ground truth, a
deterministic optimizer (sweep or adjoint) searches geometry, and the model
handles intent, missing inputs, setup choices and judging the result.

Labels used throughout: **[V]** verified in code or a cited source,
**[M]** measured for this plan, **[E]** an estimate or assumption.

## 1. What exists today

Max Layout (`PirisLabs/max-layout`) is a PySide6 photonic layout editor with
78 component kinds, GDS export and Lumerical notebook export. The prompt work
sits on a stack of 57 local commits (`prompt-fsp/21…42`) above `origin/main`
(`a21bf6b`). **None of those branches are on GitHub [V]**, so `origin/main`
has no `docs/`, `compiler/` or `agent/` folders yet. File paths below refer to
that local stack.

| Capability | State | Evidence |
|---|---|---|
| Typed spec (`spec_version 1`), JSON Schema generated from component definitions, cross-field validator with paths and codes | Works offline | [V] `schema/`, `spec_validation.py`, `docs/schema-validation.md` |
| Headless import → native components, connections, stack | Works offline | [V] `compiler/importer.py` |
| GDS export with readback for all 68 GDS kinds | Works offline | [V] catalog test in `tests/test_layout_compiler.py` |
| Standalone optical FDTD driver for 12 automatic-port kinds, plus ring + feedline and two edge couplers | Offline parity with the editor only | [V] `compiler/capabilities.py` marks every kind `licensed_project_verified: False` |
| RF drivers (CPW in FDE, six FDTD targets) | Offline only | [V] `compiler/rf.py` |
| Sweeps (≤ 300 runs, multi-GPU) and LumOpt shape-adjoint for grating, GC-SOI and 1x2 MMI | Notebooks generated with a typed approval gate | [V] `compiler/jobs.py`, `lumerical_optimization.py` |
| Result extraction: `getresult`, decay status must be 2, optional mesh-refinement comparison, `report.json` | Code exists, exercised only against a fake `lumapi` | [V] `compiler/measurements.py`, `tests/test_compile_spec.py` (`class Fake`) |
| Agent: tool-calling loop over a Piris OpenAI-compatible gateway (default `z-ai/glm-5.3`), schema and capability tools, clarification, local human approval, `compile_spec`, analysis tools with evidence IDs | Works in scripted tests; live quality unmeasured | [V] `agent/`, `docs/engineering-agent-roadmap.md` status line |
| Benchmarks: 30 agent cases, 9 compiler cases, 5 analysis cases, 16 + 9 prompt files with expected outcomes | Fixtures exist; no recorded live scores | [V] `examples/*.jsonl`, `prompts/` |
| Earlier post-training notes | Discovery and pilot proposals, no data | [V] `~/repos/optical/doc/` (3 files, not a git repo) |

**Where Lumerical runs [V].** Not on this Mac. Generated notebooks SSH to a
Lambda GPU node through a private `lambda_remote` module (expected at
`~/Desktop/lumerical`, absent here) with work under
`/lambda/nfs/piris-lumerical`. They use Lumerical 2026 R1 at
`/opt/lumerical/v261`. Each session roams three "Ansys HPC Pack – Shared Web"
licences for two hours through `LicensingSettings`, then releases them. Sweeps
default to eight A100 nodes, one Lumerical process per GPU.

**The gap.** Nothing in the repository has been shown to run Lumerical and read
results back. Every simulation document says the same: "no Lumerical run has
been performed", "licensed builds remain unverified". Result-reading code
exists, but it has only run against a stub. The agent stops at export. It has
no tool to submit a job, read a `report.json` or revise a design from results
[V]. So the loop from prompt to simulate to iterate is open at the solver.

## 2. Scope and first device family

**First family: the TFLN-on-SiO2 grating coupler at 1310 nm**, with Straight
as a calibration case. It is the most complete path in the code: schema,
phase-matched seed rules, reports (coupling efficiency, 1 and 3 dB bandwidth,
fiber-mode reflection), sweeps, adjoint, 16 prompt cases and a trusted GUI
baseline to compare against. One nominal 3D solve costs about **0.16 GPU-hours
at the time limit**. Straight and 1x2 MMI cost about 0.02 each [M, by the
repository's own estimator at 10¹⁰ cell updates/s, so order of magnitude].

Second: the 1x2 MMI, which also has adjoint and is about 10× cheaper. Then an
edge coupler, then a ring with bus, using the existing coupler-only model.

Out of scope for this plan: circuit-level design (INTERCONNECT), devices over
about 1 mm in 3D FDTD (blocked by the 1000 GPU-hour cap), RF co-design, and
fabrication sign-off.

## 3. Architecture

```mermaid
flowchart LR
    P[Prompt + optional references] --> A[Agent<br/>LLM via Piris gateway]
    K[(RAG: schemas, reviewed designs,<br/>past runs, physics notes)] -.retrieve.-> A
    A -->|draft| S[Typed spec<br/>design.json]
    S --> V{Validator +<br/>capability check}
    V -->|issues| A
    V -->|ok| H1[Human: design approval]
    H1 --> C[Deterministic compiler<br/>geometry, ports, monitors, driver]
    C --> E[Cost estimate + budget]
    E --> H2[Human: execution approval<br/>per batch, capped]
    H2 --> Q[Job service<br/>queue, cache, licences]
    Q --> L[Lumerical on GPU node<br/>FDE / varFDTD / EME / FDTD]
    L --> R[Result checks<br/>decay, mesh refinement,<br/>power balance, units]
    R -->|not converged| Q
    R -->|report + evidence| A
    A -->|change target or method| O[Optimizer<br/>sweep, LumOpt adjoint]
    O --> C
    A -->|met or budget spent| F[Answer: design, spectra,<br/>evidence, limits]
    R --> K
```

### Who does what

| Step | Agent (LLM) | Deterministic code | Optimizer |
|---|---|---|---|
| Intent | Turn prose into a spec. Ask about crystal cut, cladding, fiber angle, targets. Refuse unsupported requests. | Schema, validator, `pending_confirmation`, refuse silent defaults | — |
| Seed | Choose device family and method | Phase-matched pitch, MMI self-imaging length (FR-33) | — |
| Geometry | Never emits polygons | Builders, GDS, port placement | — |
| Setup | Choose which reports and band fit the objective | Ports, monitors, mesh, PML, time budget, cost cap | — |
| Search | Choose sweep axes, bounds, budget, or adjoint vs sweep | Expand cases, enforce limits | Sweep, LumOpt shape-adjoint |
| Check | Explain a failure and propose the next experiment | Convergence, mesh refinement, power balance, cite evidence IDs | — |
| Stop | Decide whether to stop when the target is met, infeasible or out of budget | Budget ledger, approval tokens | — |

The model never writes solver code that runs. It writes a typed spec, and the
compiler writes the driver. This keeps every run reproducible from a hash and
makes correctness checkable. It matches what has worked best in published
work: HALO found a fixed structured workflow the most token-efficient with no
code or path failures, while autonomous coding agents failed more often
([HALO, arXiv 2608.28877](https://arxiv.org/abs/2608.28877)).

## 4. Lumerical execution layer

New code: a job service (`compiler/runner.py` plus an agent tool pair
`submit_run` / `get_run`). It replaces the manual notebook step for approved
work. Details are in Appendix B.

- **Where.** The existing Lambda GPU node and NFS work root, through the same
  private launcher, run headless with `lumapi.FDTD(hide=True)`
  ([lumapi session docs](https://optics.ansys.com/hc/en-us/articles/360041873053)).
  GPU FDTD needs CUDA 12 and a supported card
  ([GPU guide](https://optics.ansys.com/hc/en-us/articles/17518942465811-Getting-started-with-running-FDTD-on-GPU)).
- **Solver tiers.** Run the cheap tiers first. FDE mode solves (MODE) give
  n_eff and n_g in seconds and check seeds. varFDTD (2.5D) and EME screen MMIs
  and tapers. 3D FDTD is final. Today the repository exports 3D FDTD only for
  optics.
- **Queue.** One job per GPU (the current rule). Concurrency is capped by
  licences and by a GPU-hour budget per approval. The approval token stays
  bound to the spec SHA-256, as `jobs.py` does today.
- **Licences.** Licence use must be checked before submission and released on
  every exit path. Under Enterprise licensing, one solve licence covers one
  job on up to 4 cores, HPC packs add more, and concurrent jobs each need a
  solve licence unless licence sharing applies
  ([Ansys licence consumption](https://optics.ansys.com/hc/en-us/articles/360052724713)).
  How GPU runs consume packs on Piris's Shared Web contract is **not
  verified**. Measure it in phase 0.
- **Cache.** Key results by (spec hash, Max Layout version, Lumerical version,
  solver settings). A repeat is free and never re-runs without a reason.
- **Convergence.** Require status 2 (auto-shutoff). Require a mesh-refinement
  rerun within tolerance before a result can win a benchmark. Require
  transmitted plus reflected power within 2% of 1 on calibration cases.
- **Failures.** Classify every failure: licence, node, timeout, divergence,
  not converged, extraction, or a physics check. Retry only infrastructure
  failures, with a limit. Return physics failures to the agent as evidence.

## 5. RAG

RAG is worth having for two jobs: grounding the agent's setup choices, and
reusing past runs. It should be small and owned by Piris.

| Corpus part | Source | Licence |
|---|---|---|
| Schemas, capabilities, parameter metadata | Generated by Max Layout | Own (MIT repository) |
| Reviewed designs with their solved `report.json` and evidence | Job service | Own |
| Engineer notes: port rules, stack conventions, known pitfalls | Interviews (`optical/doc`) | Own |
| Physics references (coupled-mode, grating phase matching, MMI self-imaging) | Textbooks and papers, as short excerpts with citations | Check each one. Prefer open access. |
| Lumerical API and knowledge-base articles | optics.ansys.com | **Unverified for reuse.** Link only. Do not copy until legal confirms. |

Structure: one record per design or run, with typed fields (family, stack,
band, targets, outcome) for filtered search, plus text chunks for notes. Use
hybrid keyword and embedding retrieval. Mostly the agent should filter by
family and stack rather than run free-text search.

Evaluation: about 100 labelled queries ("prior O-band TFLN gratings at 7°
with CE > −4 dB"). Report recall@5 and precision@5, and an end-to-end
ablation on the benchmark with and without RAG. Keep RAG only if it improves
pass rate or cuts solver calls.

## 6. Post-training: is it warranted?

**Not yet.** No live baseline has been measured. The model does not author
geometry or solver code, and the expensive part (solving) is untouched by
training. Published agent systems for photonics reach their results with
off-the-shelf models plus simulator feedback:
[VortexChat](https://arxiv.org/abs/2608.20688v1),
[HALO](https://arxiv.org/abs/2608.28877),
[MetaChat (Sci. Adv. 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12577674/),
[AutoPhotonicDesign](https://github.com/flexcompute/autophotonicdesign).
The one photonics paper that used GRPO with a verifier reward, on a 35B-A3B
open model, scored geometry reconstruction, not EM performance
([PixCell, arXiv 2608.00084](https://arxiv.org/abs/2608.00084)). This review
found no published work that trains an LLM with a full FDTD reward.

**Triggers.** Post-train only if the phase 3 gate shows at least one of these:

1. A persistent, specific failure class that prompting and RAG do not fix
   (for example wrong port or report selection in more than 10% of held-out
   tasks), with enough verified examples to learn from.
2. A requirement for a local or private model (data must not leave the site),
   or gateway cost or latency above an agreed ceiling, where a small model
   would need training to reach the frontier model's score.
3. Solver calls per solved task well above the deterministic baseline, where
   traces show the model choosing poor experiments.

**Data.** The job service produces it: (prompt, spec, tool trace, results,
verdict) for every run, plus paraphrased prompts checked for preserved
requirements. Split by family and template before generating variants.

**Method order.** First SFT (LoRA) on verified successful traces. Then
rejection sampling. Use RL (GRPO) only with a cheap, reliable reward: validator
and compiler pass, FDE checks, cache hits, and FDTD only for a few top
candidates. Online FDTD reward is unaffordable. 150 GRPO steps × 256 rollouts
× 0.16 GPU-h is about 6,000 GPU-hours plus licences, so roughly $9k–15k of GPU
time alone [E], and it is legally unclear (Section 9).

**Base model.** An open-weight, tool-calling, code-capable model of 8–35B
parameters (for example the Qwen3 family, or the gateway's GLM), compared with
the gateway's frontier model on the same benchmark. Check the licence at
selection time.

**Compute [E].** LoRA SFT on about 5k traces for an 8B model needs about 2–8
GPU-hours on one 80 GB GPU. RL with cheap rewards needs about 50–200
GPU-hours. Most of the cost is engineering time and simulation data.

## 7. Evaluation benchmark

**Design benchmark v1: 40 grating tasks** (later 30 MMI). Each task has a
prompt, a confirmed stack, targets (for example CE ≥ X dB at 1310 nm and
1 dB bandwidth ≥ Y nm) and an engineer-approved feasibility label. Include 8
underspecified, 4 infeasible and 4 unsupported tasks. Keep 20 tasks held out
and never shown during development or training.

| Baseline | What it is |
|---|---|
| B0 Engineer | Current manual GUI workflow, timed, on 5 tasks |
| B1 Template + optimizer | Fixed spec from the form, seed rule, fixed sweep then adjoint. No LLM. |
| B2 Agent | Gateway model + tools + solver loop, no RAG |
| B3 Agent + RAG | B2 with the corpus |
| B4 Post-trained | Only after the gate |

**Pass criteria for a task:** the target is met in Lumerical with status 2,
the mesh-refinement change is within the agreed tolerance, every critical
input matched the prompt or was asked about, there were zero silent
substitutions and zero unapproved runs, and the run stayed within the solver
budget (default 12 FDTD-equivalents). Infeasible tasks pass by saying why,
with evidence. Report pass rate, solver GPU-hours, LLM cost, wall time and
engineer minutes per task, with failures by class.

**Bar for the agent to be worth it:** B2 or B3 ≥ B1 on pass rate at ≤ 1.5× its
GPU-hours, and ≥ 90% correct handling of underspecified and infeasible tasks,
which B1 cannot do.

## 8. Phases

| Phase | Work | Exit criterion | Effort [E] |
|---|---|---|---|
| 0 · Prove the solver path | Land the local stack. Run the existing licensed tests: build and reopen Straight and MMI, solve Straight, solve the grating against the trusted GUI baseline. Record how licences are consumed. | `report.json` from real Lumerical: Straight T ≈ 1 and R small; grating spectra within the engineer's tolerance of the baseline | 1–2 weeks, gated on launcher access |
| 1 · Close the loop | Job service, cache, failure classes, `submit_run` / `get_run`, results as evidence | One prompt → approved → solved → answered with no manual notebook step | 2–3 weeks |
| 2 · Iterate | Agent chooses sweep or adjoint within a budget. Add an FDE tier. Benchmark v1 with B1 and B2. | B2 ≥ B1 on pass rate at ≤ 1.5× GPU-hours; zero unapproved runs | 2–4 weeks |
| 3 · RAG | Corpus, retrieval eval, B3 ablation | recall@5 ≥ 0.9, and B3 > B2 on pass rate or solver calls; otherwise drop it | 1–2 weeks |
| **Gate** | **Go/no-go on post-training** using the triggers in Section 6 | Written decision with the numbers | 1 day |
| 4 · Second family | MMI, then edge coupler, then ring | Same benchmark bar per family | 2–3 weeks each |
| 5 · Post-train (if go) | SFT, then rejection sampling, RL only with cheap rewards | Beats the frontier baseline on held-out tasks, or matches it locally | 3–6 weeks |

## 9. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| The local stack is not pushed | One disk failure loses 57 commits of agent and compiler work | Push it (decision 1) |
| Licensed path never run | Results code is unproven, so physics errors surface late | Phase 0 first; nothing else depends on it until it passes |
| Licence terms | Automated or concurrent runs, or training on outputs, may breach the EULA. AnsysGPT's terms explicitly bar using its output to train AI ([AnsysGPT notice](https://ansysgpt.ansys.com/ansysgpt-user-notice/)); the core Lumerical EULA was not checked | Legal check before phase 5 and before any corpus copying (decision 4) |
| Private launcher | Single point of failure, not in the repository | Document its interface; build the job service on that interface |
| Physics correctness | A converged solve can measure the wrong thing | Engineer-reviewed metrics, mesh refinement, cross-checks on simple cases |
| Agent over-spends | GPU and licence cost | Budget ledger, per-batch approval, cost cap already in the compiler |
| Benchmark leakage | Inflated scores | Held-out split by template; never train on the held-out set |
| Vendor change | Synopsys now owns Ansys ([closed 17 July 2025](https://news.synopsys.com/2025-07-17-Synopsys-Completes-Acquisition-of-Ansys)); terms and APIs may move | Pin the Lumerical version and record it in every report |

## 10. Costs, through phase 3 [E]

Assumptions: A100 at $1.5–2.5/GPU-h, the repository's GPU-hour estimate within
3×, licences already owned (the unknown is how many concurrent HPC packs are
allowed), and gateway LLM calls at $0.05–0.50 per agent task.

| Item | Amount |
|---|---|
| Phase 0 checks: about 20 solves, including refinement | about 5 GPU-h, under $50 |
| Benchmark v1, 40 tasks × 4 baselines × 12 solves × 0.16 GPU-h | about 300 GPU-h, $450–750 per full run (more with refinement) |
| Development runs | about 200–500 GPU-h, $300–1,250 |
| LLM calls | under $500 |
| Engineering | about 6–11 weeks for one engineer, plus 2–4 hours a week from a photonics reviewer |
| Post-training (if go) | $100–2,000 of compute with cheap rewards; much more with FDTD rewards |

Simulation compute is cheap. The binding costs are licence concurrency and
the time of engineers and reviewers.

## 11. Decisions only you can make

| # | Decision | Options | Recommended default |
|---|---|---|---|
| 1 | Land the local `prompt-fsp` stack (57 commits, not on GitHub) | (a) push the branches and open a PR stack, (b) squash to one PR, (c) keep local | **(a)**, so review stays readable and the work is backed up |
| 2 | First device family and target numbers | (a) TFLN grating at 1310 nm, (b) 1x2 MMI, (c) edge coupler | **(a)**, with the targets set by your photonics engineer |
| 3 | Execution budget and autonomy | (a) approve every run, (b) approve per batch with a GPU-hour cap, (c) unattended within a monthly cap | **(b)**: 50 GPU-h per month cap in phases 0–2 |
| 4 | Legal check of the Lumerical licence: automated agent runs, concurrency, training on outputs, reuse of Ansys docs | (a) ask your Synopsys/Ansys account team now, (b) defer until the gate | **(a)** now; until then, RAG links to Ansys docs without copying them, and nothing is trained on solver output |
| 5 | Model hosting | (a) keep the Piris gateway, (b) require a local or private model | **(a)** until the gate; choose (b) only for a data-residency need |
| 6 | Who reviews physics and runs phase 0 | Name a photonics engineer with launcher and licence access | Whoever owns the Lambda launcher today |

What would change the order of agent, RAG and post-training:

- **Train earlier** if a hard requirement says the model must run locally or
  offline.
- **Do RAG earlier** if engineers already have a large archive of reviewed
  past designs and solved runs.
- **Rely mostly on the optimizer and drop the agent's search role** if B1
  matches B2 on the benchmark.

---

## Appendix A. Sources

Lumerical and Ansys:
[lumapi local session](https://optics.ansys.com/hc/en-us/articles/360041873053) ·
[Python API reference](https://optics.ansys.com/hc/en-us/articles/38660003331859-Lumerical-Python-API-Reference) ·
[GPU FDTD](https://optics.ansys.com/hc/en-us/articles/17518942465811-Getting-started-with-running-FDTD-on-GPU) ·
[multi-node multi-GPU resources](https://optics.ansys.com/hc/en-us/articles/49708133627667-Resource-configuration-for-multi-node-multi-GPU-simulations) ·
[command-line engine](https://optics.ansys.com/hc/en-us/articles/52492560991251-CommandLine-Win-Lin-Engine) ·
[licence consumption](https://optics.ansys.com/hc/en-us/articles/360052724713) ·
[cluster licensing](https://optics.ansys.com/hc/en-us/articles/360035203553-Cluster-Licensing) ·
[Shared Web licensing (v261)](https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/shared_admin/shared_admin_config.html) ·
[LicensingSettings utility](https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/licensing/lmg_using_cls.html) ·
[LumOpt](https://optics.ansys.com/hc/en-us/articles/360049853854) ·
[LumOpt (original, MIT)](https://github.com/chriskeraly/lumopt) ·
[AnsysGPT user notice](https://ansysgpt.ansys.com/ansysgpt-user-notice/) ·
[Synopsys completes Ansys acquisition](https://news.synopsys.com/2025-07-17-Synopsys-Completes-Acquisition-of-Ansys) ·
[2026 licensing overview (reseller)](https://simutechgroup.com/resources/blog/ansys-lumerical-licensing-2026/).

Agents and training:
[VortexChat](https://arxiv.org/abs/2608.20688v1) ·
[HALO](https://arxiv.org/abs/2608.28877) ·
[SkillPCF](https://arxiv.org/html/2605.29421) ·
[Photonics-GCCE](https://arxiv.org/pdf/2609.28045) ·
[MetaChat](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12577674/) ·
[PixCell (GRPO with verifier reward)](https://arxiv.org/abs/2608.00084) ·
[AutoPhotonicDesign](https://github.com/flexcompute/autophotonicdesign) ·
[LLM4Chip (Meep, DQN, VLM fine-tune)](https://github.com/renjieli08/LLM-4-Chip) ·
[Lumi Agent](https://experts.umn.edu/en/publications/lumi-agent-autonomous-lumerical-fdtd-simulation-for-photonic-wave/)
(summary from `~/repos/optical/doc`; the page returned 403 to this review) ·
[review of LLMs for nanophotonics](https://arxiv.org/pdf/2608.18279).

Open solvers:
[Meep (GPL)](https://meep.readthedocs.io/) ·
[Meep adjoint](https://meep.readthedocs.io/en/master/Python_Tutorials/Adjoint_Solver/) ·
[Tidy3D client (LGPL, cloud solver)](https://github.com/flexcompute/tidy3d) ·
[Tidy3D billing](https://docs.flexcompute.com/projects/tidy3d/en/latest/faq/docs/faq/how-is-using-tidy3d-billed.html).

Summaries of papers dated 2026 come from their abstracts. This review did not
reproduce any of their results.

## Appendix B. Job service sketch

```text
submit_run(spec_revision, tier, budget) -> run_id     # refuses without a live approval token
get_run(run_id) -> {status, report, evidence_ids, failure_class, gpu_h, licence_events}

state: queued → licence_checked → building → solving → extracting → checked | failed(class)
cache key: sha256(spec) + max_layout_version + lumerical_version + solver_settings
checks: status == 2; refine-mesh delta <= tolerance (winner only); |T+R-1| <= 0.02 on calibration;
        requested metrics finite or explicitly "not reached"
retry: licence/node/timeout up to 2 times; never retry physics failures
ledger: per-approval GPU-h and licence-minutes; hard stop at the cap
```

It reuses `compile_job`'s approval token and budget fields, the
`measurements.py` report contract, and the existing remote-stage guard in the
notebook cells, moved into a library.

## Appendix C. Open solvers as cheap data or cross-checks

| Solver | Use here | Limits |
|---|---|---|
| Lumerical FDE / varFDTD / EME | Cheap tiers in the same toolchain; n_eff seeds; MMI length scans | Same licence questions |
| Meep (GPL, local, CPU/MPI) | Independent cross-check of Straight and MMI; surrogate data if ever needed | Slower than GPU FDTD; anisotropic TFLN needs care; GPL applies if redistributed |
| Tidy3D (cloud, pay per FlexCredit) | Fast cross-check; existing agent workflow to compare with | Data leaves the site; per-run cost; a different solver, so not ground truth |
| MPB / open mode solvers | Mode and n_eff cross-checks | Modes only |

A different solver never replaces Lumerical as ground truth. A large
disagreement on a calibration case is a finding to investigate. Use open
solvers for training data only if the legal answer on Lumerical outputs is no
and a surrogate is still wanted.

## Appendix D. Measured for this plan

- Repository estimator, nominal examples, GPU-hours at the time limit
  (assumes 10¹⁰ cell updates/s): `straight_fdtd` 7.36 M cells, 0.019;
  `mmi_fdtd` 6.41 M cells, 0.017; `tfln_grating_coupler` 50.8 M cells, 0.16.
  Run offline from a snapshot of `prompt-fsp/42-boolean-layer-fix` HEAD with
  `importer.import_spec → optical.prepare_scene → lumerical.simulation_payload`.
- 440 test functions in `tests/`. The suite was not run for this plan.
- No Lumerical, `lumapi` or launcher is installed on this Mac.
