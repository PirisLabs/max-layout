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


@pytest.mark.parametrize("repeat", [False, True])
def test_oversized_batch_gets_one_bounded_replan(repeat):
    design = Design()
    agent = Orchestrator(None, design.registry, Limits(model_calls=3, tool_calls=3))

    class Model:
        def complete(self, messages, tools, max_tokens):
            if agent.calls == 1:
                return {"role": "assistant", "tool_calls": [
                    dict(id="initial", type="function", function=dict(name="get_spec_format", arguments="{}"))]}
            if agent.calls == 3:
                assert "No calls in that batch ran. 2 calls remain" in messages[-1]["content"]
                if not repeat:
                    agent.finished = True
                    return {"role": "assistant", "tool_calls": [
                        dict(id="small", type="function", function=dict(name="get_spec_format", arguments="{}"))]}
            return {"role": "assistant", "tool_calls": [
                dict(id=str(i), type="function", function=dict(name="validate_spec", arguments='{"spec":{}}'))
                for i in range(3)]}

    agent.model = Model()
    if repeat:
        with pytest.raises(StopAgent, match="Tool call budget"):
            agent.run("system", "prompt")
        assert agent.trace == ["get_spec_format"]
    else:
        agent.run("system", "prompt")
        assert agent.trace == ["get_spec_format", "get_spec_format"]
    assert agent.calls == 3 and design.revision == 0
    assert agent.rejected_batches[0] == dict(turn=2, requested=3, remaining=2)
