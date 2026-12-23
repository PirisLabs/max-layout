"""Optional Piris OpenAI-compatible chat client. Credentials stay in the adapter."""
import math
import os
from urllib.parse import urlsplit

from .orchestrator import StopAgent


class Piris:
    def __init__(self):
        from openai import OpenAI
        import httpx

        key = os.environ.get("PIRIS_API_KEY", "").strip()
        url = os.environ.get("PIRIS_API_URL", "https://api.pirislabs.io/v1").strip()
        self.model = os.environ.get("PIRIS_MODEL", "z-ai/glm-5.3").strip()
        self.effort = os.getenv("PIRIS_REASONING_EFFORT", "").strip().lower()
        if self.effort and self.effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Invalid PIRIS_REASONING_EFFORT")
        if not key:
            raise ValueError("Set PIRIS_API_KEY")
        if not self.model:
            raise ValueError("Set PIRIS_MODEL to a tool-capable model")
        endpoint = urlsplit(url)
        if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
                or endpoint.query or endpoint.fragment):
            raise ValueError("PIRIS_API_URL must be an HTTPS base URL without credentials or query")
        self.costs = []
        self.usage = []
        self.finish_reasons = []
        self.host = endpoint.hostname
        self.client = OpenAI(api_key=key, base_url=url, max_retries=2, timeout=120,
                             http_client=httpx.Client(follow_redirects=False))

    def complete(self, messages, tools, max_tokens):
        from openai import OpenAIError

        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, tool_choice="auto",
                max_tokens=max_tokens, **({"reasoning_effort": self.effort} if self.effort else {}))
        except OpenAIError as exc:
            code = getattr(exc, "status_code", None)
            raise StopAgent(f"Chat request failed ({code or type(exc).__name__})") from None
        usage = getattr(response, "usage", None)
        tokens = {key: getattr(usage, key, None)
                  for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", getattr(usage, "reasoning_tokens", None))
        if reasoning is not None:
            tokens["reasoning_tokens"] = reasoning
        self.usage.append(tokens)
        cost = getattr(usage, "cost", None)
        if cost is None:
            cost = getattr(response, "cost", None)
        try:
            cost = float(cost) if not isinstance(cost, bool) else None
        except (ValueError, TypeError, OverflowError):
            cost = None
        self.costs.append(cost if cost is not None and math.isfinite(cost) and cost >= 0 else None)
        choice = response.choices[0] if response.choices else None
        reason = choice.finish_reason if choice else None
        self.finish_reasons.append(reason)
        if choice is None:
            raise StopAgent("Missing model reply")
        message = choice.message
        if reason == "length":
            raise StopAgent("Truncated model reply (length)")
        if reason == "content_filter" or getattr(message, "refusal", None):
            raise StopAgent("Model refusal")
        if reason not in ("tool_calls", "stop"):
            raise StopAgent(f"Unexpected model finish reason ({reason})")
        if not message:
            raise StopAgent("Missing model reply")
        result = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            result["tool_calls"] = [call.model_dump(exclude_none=True) for call in message.tool_calls]
            if getattr(message, "reasoning_content", None):
                result["reasoning_content"] = message.reasoning_content
        return result

    def close(self):
        self.client.close()
