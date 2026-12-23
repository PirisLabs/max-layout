import json

import pytest

from max_layout.agent.orchestrator import StopAgent
from max_layout.agent.provider import Piris

pytest.importorskip("openai")
import httpx


def test_sdk_tool_call_roundtrip(monkeypatch):
    monkeypatch.setenv("PIRIS_API_KEY", "test-only")
    monkeypatch.setenv("PIRIS_API_URL", "https://test.invalid/v1")
    monkeypatch.setenv("PIRIS_MODEL", "test-model")
    calls = []

    def send(client, request, **kwargs):
        body = json.loads(request.content)
        assert str(request.url) == "https://test.invalid/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-only"
        assert body["model"] == "test-model" and body["tool_choice"] == "auto"
        assert body["tools"][0]["function"]["name"] == "list_components"
        calls.append(body)
        if len(calls) == 2:
            assert body["messages"][-1]["tool_call_id"] == "a"
            return httpx.Response(401, request=request, json={"error": {"message": "test-only"}})
        message = dict(role="assistant", content=None, tool_calls=[
            dict(id="a", type="function", function=dict(name="list_components", arguments="{}"))])
        return httpx.Response(200, request=request, json=dict(id="test", object="chat.completion",
            created=1, model="test-model", choices=[dict(index=0, finish_reason="tool_calls", message=message)]))

    monkeypatch.setattr(httpx.Client, "send", send)
    model = Piris()
    tools = [dict(type="function", function=dict(name="list_components"))]
    try:
        reply = model.complete([dict(role="user", content="hi")], tools, 4000)
        assert model.usage == [dict(prompt_tokens=None, completion_tokens=None, total_tokens=None)]
        assert reply["tool_calls"][0]["id"] == "a"
        with pytest.raises(StopAgent, match="401") as error:
            model.complete([reply, dict(role="tool", tool_call_id="a", content="{}")], tools, 4000)
        assert "test-only" not in str(error.value)
    finally:
        model.close()


def test_configuration(monkeypatch):
    for name in ("PIRIS_MODEL", "PIRIS_API_URL", "PIRIS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="PIRIS_API_KEY"):
        Piris()
    monkeypatch.setenv("PIRIS_API_KEY", "test-only")
    model = Piris()
    assert model.model == "z-ai/glm-5.3" and model.host == "api.pirislabs.io"
    model.close()
    monkeypatch.setenv("PIRIS_API_URL", "http://test.invalid")
    with pytest.raises(ValueError, match="HTTPS"):
        Piris()


def test_sdk_transient_retries_and_effort(monkeypatch):
    monkeypatch.setenv("PIRIS_API_KEY", "test-only")
    monkeypatch.setenv("PIRIS_API_URL", "https://test.invalid/v1")
    monkeypatch.setenv("PIRIS_REASONING_EFFORT", "medium")
    attempts = []

    def send(client, request, **kwargs):
        attempts.append(json.loads(request.content))
        if len(attempts) == 1:
            raise httpx.ConnectError("offline", request=request)
        if len(attempts) == 2:
            return httpx.Response(429, request=request, headers={"retry-after-ms": "1"})
        return httpx.Response(200, request=request, json=dict(id="test", object="chat.completion",
            created=1, model="test-model", usage=dict(prompt_tokens=8, completion_tokens=2, total_tokens=10, cost=0.01),
            choices=[dict(index=0, finish_reason="stop",
            message=dict(role="assistant", content="done"))]))

    monkeypatch.setattr(httpx.Client, "send", send)
    model = Piris()
    try:
        assert model.complete([dict(role="user", content="test")], [], 12000)["content"] == "done"
        assert model.usage == [dict(prompt_tokens=8, completion_tokens=2, total_tokens=10)]
        assert model.costs == [0.01]
        assert len(attempts) == 3 and all(a["reasoning_effort"] == "medium" for a in attempts)
    finally:
        model.close()


@pytest.mark.parametrize("reason,refusal,error", [
    ("length", None, "Truncated"),
    ("stop", "Declined", "refusal"),
    ("content_filter", None, "refusal"),
    (None, None, "Missing"),
])
def test_finish_telemetry_survives_failed_reply(monkeypatch, reason, refusal, error):
    monkeypatch.setenv("PIRIS_API_KEY", "test-only")
    monkeypatch.setenv("PIRIS_API_URL", "https://test.invalid/v1")

    def send(client, request, **kwargs):
        choices = [dict(index=0, finish_reason=reason,
                        message=dict(role="assistant", content=None, refusal=refusal))] if reason else []
        return httpx.Response(200, request=request, json=dict(
            id="mock", object="chat.completion", model="mock", created=1, choices=choices, cost="0.025",
            usage=dict(prompt_tokens=18, completion_tokens=12000, total_tokens=12018,
                       completion_tokens_details=dict(reasoning_tokens=11900))))

    monkeypatch.setattr(httpx.Client, "send", send)
    client = Piris()
    try:
        with pytest.raises(StopAgent, match=error):
            client.complete([], [], 12000)
        assert client.finish_reasons == [reason]
        assert client.usage[0]["reasoning_tokens"] == 11900
        assert client.costs == [.025]
    finally:
        client.close()
