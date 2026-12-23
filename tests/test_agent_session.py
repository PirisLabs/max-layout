from copy import deepcopy
import json
from pathlib import Path

import pytest

from max_layout.agent.orchestrator import StopAgent
from max_layout.agent.session import Session

SPEC = json.loads((Path(__file__).resolve().parents[1] / "examples/tfln_grating_coupler.json").read_text())


class Script:
    def __init__(self, *steps):
        self.steps = iter(enumerate(steps))

    def complete(self, messages, tools, max_tokens):
        i, (name, args) = next(self.steps)
        return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                    function=dict(name=name, arguments=json.dumps(args)))])


def test_human_gate_and_revisions():
    session = Session(None)
    execute = session.registry.execute
    session.design.validate_spec(SPEC)
    with pytest.raises(ValueError, match="support"):
        execute("compile_spec", '{"revision":1}')
    session.design.check_compiler_support(1)
    with pytest.raises(ValueError):
        execute("compile_spec", '{"revision":1,"approved":true}')
    with pytest.raises(StopAgent, match="review"):
        execute("compile_spec", '{"revision":1}')
    session.design.validate_spec(SPEC)
    with pytest.raises(ValueError, match="Stale"):
        execute("compile_spec", '{"revision":1}')
    assert not session.artifacts


def test_clarify_edit_and_compile():
    changed = deepcopy(SPEC)
    changed["stack"]["etch_depth_um"] = .18
    steps = [("request_clarification", {"questions": ["Which cut?"]})]
    for i, spec in enumerate([SPEC, changed], 1):
        steps.extend([("validate_spec", {"spec": spec, "quotes": {
            "tfln_crystal_cut": "X-cut", "propagation_direction": "+Y",
            "angle_theta": "7 degrees", "fiber_offset": "5 um"}}), ("check_compiler_support", {"revision": i}),
                      ("compile_spec", {"revision": i})])
    reviews = []

    def review(info):
        reviews.append(info)
        return "change etch to 180 nm" if len(reviews) == 1 else "approve"

    agent = Session(Script(*steps), ask=lambda questions: "X-cut", review=review)
    outputs = agent.run("Build a TFLN grating, propagation +Y, fiber angle 7 degrees, fiber offset 5 um")
    assert json.loads(outputs["design.json"]) == changed
    assert reviews[1]["changes"] and reviews[0]["answers"][0]["answer"] == "X-cut"
    assert "INPUT_SPEC" in outputs["design.py"]
    assert "INPUT_SPEC" not in json.dumps(agent.messages)


def test_json_only_with_baseline_and_cancel():
    steps = [("validate_spec", {"spec": SPEC}), ("save_spec", {"revision": 1})]
    agent = Session(Script(*steps), json_only=True, review=lambda info: None)
    with pytest.raises(StopAgent, match="Cancelled"):
        agent.run("edit", baseline=SPEC)
    assert not agent.artifacts
    assert "compile_spec" not in [d["function"]["name"] for d in agent.registry.definitions()]


def test_layout_preflight_reuses_checked_artifacts(tmp_path):
    from max_layout.compiler.artifacts import save_artifacts
    spec = json.loads((Path(__file__).resolve().parents[1] / "examples/connected_layout.json").read_text())
    steps = [("validate_spec", {"spec": spec}), ("check_compiler_support", {"revision": 1}),
             ("compile_spec", {"revision": 1})]
    target = tmp_path / "layout"

    def approve(info):
        assert set(info["outputs"]) == {"design.json", "layout.gds", "layout.py", "manifest.json", "project.json"}
        assert info["layout"]["components"][1]["attachment"]["target_uid"] == 1
        assert info["layout"]["polygon_count"] > 0
        assert not target.exists()
        return "approve"

    agent = Session(Script(*steps), review=approve)
    files = agent.run("Make a straight connected to an Euler bend. Layout only.")
    assert files["layout.gds"] is agent.design.artifacts["layout.gds"]
    assert "EMBEDDED_EDITOR_PYZ" not in json.dumps(agent.messages)
    save_artifacts(target, files)
    assert (target / "layout.gds").read_bytes() == files["layout.gds"]
    with pytest.raises(FileExistsError):
        save_artifacts(target, files)


def test_electrode_omission_visible_before_approval():
    spec = json.loads((Path(__file__).resolve().parents[1] / "examples/straight_fdtd.json").read_text())
    spec["components"][0]["kind"] = "MZI + CPW modulator"
    steps = [("validate_spec", {"spec": spec, "quotes": {"tfln_crystal_cut": "X-cut", "propagation_direction": "+Y"}}),
             ("check_compiler_support", {"revision": 1}), ("compile_spec", {"revision": 1})]
    reviews = []
    session = Session(Script(*steps), review=lambda info: reviews.append(info) or "approve")
    session.run("Simulate an MZI + CPW modulator, X-cut, propagation +Y")
    assert any("electrodes" in warning["message"] for warning in reviews[0]["warnings"])


def test_large_reference_lookup_and_compilation():
    source = {"spec_version": 1, "components": [
        {"id": "private" + "x" * 45000, "kind": "Straight"},
        {"id": "guide", "kind": "Straight", "params": {"length": 75}}]}
    result = {"spec_version": 1, "components": [dict(source["components"][1], id="A2")]}
    model = Script(("list_references", {}),
                   ("get_reference_component", {"id": "A", "index": 2}),
                   ("validate_spec", {"spec": result}),
                   ("check_compiler_support", {"revision": 1}),
                   ("compile_spec", {"revision": 1}))
    session = Session(model, review=lambda info: "approve")
    files = session.run("Copy only the second straight for layout.", devices={"A": source}, reference_mode=True)
    assert "private" not in json.dumps(session.messages)
    assert json.loads(session.messages[5]["content"]) == source["components"][1]
    assert json.loads(files["design.json"]) == result
    assert "project.json" in files
