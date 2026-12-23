"""Bounded chat-completions tool loop. Only local handlers can finish a job."""
import json
from dataclasses import dataclass
from typing import Protocol


class Model(Protocol):
    def complete(self, messages, tools, max_tokens): ...


@dataclass(frozen=True)
class Limits:
    model_calls: int = 18
    tool_calls: int = 25
    repairs: int = 3
    questions: int = 3
    input_bytes: int = 128000
    output_tokens: int = 12000
    tool_bytes: int = 20000


class StopAgent(RuntimeError):
    """An explicit stop, never a successful completion."""


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Orchestrator:
    def __init__(self, model: Model, registry, limits=Limits()):
        self.model = model
        self.registry = registry
        self.limits = limits
        self.messages = []
        self.trace = []
        self.calls = 0
        self.invalid = 0
        self.rejected_batches = []
        self.finished = False
        self.progress = None

    def run(self, system, prompt):
        if self.messages:
            raise StopAgent("Start a fresh session for another request")
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        tools = self.registry.definitions()
        seen = set()
        while self.calls < self.limits.model_calls:
            if len(encode([self.messages, tools]).encode()) > self.limits.input_bytes:
                raise StopAgent("Context budget exceeded")
            self.calls += 1
            if self.progress:
                self.progress("model", self.calls)
            reply = self.model.complete(self.messages, tools, self.limits.output_tokens)
            calls = reply.get("tool_calls") or []
            if not calls:
                # Model prose cannot certify a design, create artifacts or report a solve.
                self.messages.append({"role": "assistant", "content": reply.get("content") or ""})
                self.messages.append({"role": "user", "content":
                                      "No artifact produced. Use a tool or report the unsupported requirement."})
                continue
            if len(self.trace) + len(calls) > self.limits.tool_calls:
                remaining = self.limits.tool_calls - len(self.trace)
                self.rejected_batches.append(dict(turn=self.calls, requested=len(calls), remaining=remaining))
                reason = (f"Tool call budget exceeded ({len(self.trace)} used, "
                          f"{len(calls)} requested together, limit {self.limits.tool_calls}).")
                if (not self.trace or remaining <= 0 or self.calls >= self.limits.model_calls
                        or len(self.rejected_batches) > 1):
                    raise StopAgent(reason + " Increase --max-tool-calls when resuming.")
                # Reject the entire batch before dispatch. One bounded replan
                # can use earlier results without replaying any side effects.
                self.messages.append({"role": "user", "content": reason +
                                      f" No calls in that batch ran. {remaining} calls remain. "
                                      "Use existing summaries or a bulk query and reserve calls to finish."})
                continue
            for call in calls:
                call_id = call.get("id")
                if (not isinstance(call_id, str) or not call_id or call_id in seen
                        or call.get("type") != "function" or not isinstance(call.get("function"), dict)
                        or not isinstance(call["function"].get("name"), str)):
                    raise StopAgent("Malformed or duplicate tool call")
                seen.add(call_id)
            self.messages.append(reply)
            for call in calls:
                fn = call["function"]
                name = fn["name"]
                self.trace.append(name)
                if self.progress:
                    self.progress("tool", name)
                try:
                    result = self.registry.execute(name, fn.get("arguments"))
                    content = encode(result)
                    if self.progress and name in {"validate_spec", "check_compiler_support"}:
                        self.progress(name, result)
                    if name == "validate_spec" and not result["valid"] and not result["requires_input"]:
                        self.invalid += 1
                        if self.invalid > self.limits.repairs:
                            raise StopAgent("Validation repair budget exceeded")
                except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError) as exc:
                    content = encode({"error": str(exc)[:600]})
                    if self.progress:
                        self.progress("tool_error", name)
                if len(content.encode()) > self.limits.tool_bytes:
                    content = encode({"error": "Result too large. Narrow the request."})
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
                if self.finished:
                    return
        raise StopAgent("Model call budget exceeded")
