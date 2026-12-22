import json

import pytest

from max_layout.agent.orchestrator import Limits, Orchestrator, StopAgent
from max_layout.agent.tools import Design


def test_auto_loop_multi_call_and_repair():
    class Script:
        def complete(self, messages, tools, max_tokens):
            assert tools and max_tokens == Limits().output_tokens
            if len(messages) == 2:
                return {"role": "assistant", "tool_calls": [
                    dict(id=name, type="function", function=dict(name=name, arguments="{}"))
                    for name in ("unknown", "get_spec_format")]}
            assert [m["tool_call_id"] for m in messages[-2:]] == ["unknown", "get_spec_format"]
            assert "error" in json.loads(messages[-2]["content"])
            assert "required" in json.loads(messages[-1]["content"])
            return {"role": "assistant", "content": "The simulation ran successfully"}

    agent = Orchestrator(Script(), Design().registry, Limits(model_calls=2))
    with pytest.raises(StopAgent, match="Model call budget"):
        agent.run("system", "prompt")
    assert agent.calls == 2 and not agent.finished


def test_budget_before_any_tool_executes():
    class Script:
        def complete(self, *args):
            return {"tool_calls": [dict(id="1", type="function", function=dict(
                name="validate_spec", arguments='{"spec":{}}'))]}
    design = Design()
    with pytest.raises(StopAgent, match="Tool call budget"):
        Orchestrator(Script(), design.registry, Limits(tool_calls=0)).run("system", "prompt")
    assert design.revision == 0
