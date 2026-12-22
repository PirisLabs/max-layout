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

    agent = Session(Script(*steps), ask=lambda questions: "X-cut", review=review, confirm=lambda row: True)
    outputs = agent.run("Build a TFLN grating, propagation +Y, fiber angle 7 degrees, fiber offset 5 um")
    assert json.loads(outputs["design.json"]) == changed
    assert reviews[1]["changes"] and reviews[0]["answers"][0]["answer"] == "X-cut"
    assert "INPUT_SPEC" in outputs["design.py"]
    assert "INPUT_SPEC" not in json.dumps(agent.messages)


def test_json_only_with_baseline_and_cancel():
    steps = [("validate_spec", {"spec": SPEC}), ("save_spec", {"revision": 1})]
    agent = Session(Script(*steps), json_only=True, confirm=lambda row: True, review=lambda info: None)
    with pytest.raises(StopAgent, match="Cancelled"):
        agent.run("edit", baseline=SPEC)
    assert not agent.artifacts
    assert "compile_spec" not in [d["function"]["name"] for d in agent.registry.definitions()]
