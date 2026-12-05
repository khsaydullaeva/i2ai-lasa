"""Switchable LLM backends for the agent: Claude, DeepSeek, Kimi.

Choose with the env var LASA_PROVIDER (claude | deepseek | kimi) or in the app.
Each backend runs ONE model turn and returns a normalised result, so the agent
loop, tools and guardrails are identical across providers - which makes the
comparison fair.

API keys (put them in .env):
  ANTHROPIC_API_KEY   for claude    model: LASA_CLAUDE_MODEL   (default claude-opus-5-5)
  DEEPSEEK_API_KEY    for deepseek  model: LASA_DEEPSEEK_MODEL (default deepseek-flash)
  MOONSHOT_API_KEY    for kimi      model: LASA_KIMI_MODEL     (default kimi-k3.1-pro)
Model ids / base URLs checked against the providers' docs on 2026-11-14.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# USD per 1M tokens (input, output).  DeepSeek: peak-hour cache-miss price.
# Kimi: price page was empty when checked - fill in from platform.kimi.ai/docs/pricing/chat.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "deepseek-flash": (0.30, 1.20), "deepseek-v4-pro": (1.32, 3.96),
    "kimi-k3.1-pro": (None, None), "kimi-k3": (None, None),
}

PROVIDERS = {
    "claude": dict(key="ANTHROPIC_API_KEY", model_env="LASA_CLAUDE_MODEL", default="claude-opus-5-5"),
    "deepseek": dict(key="DEEPSEEK_API_KEY", model_env="LASA_DEEPSEEK_MODEL", default="deepseek-flash",
                     base_url="https://api.deepseek.com"),
    "kimi": dict(key="MOONSHOT_API_KEY", model_env="LASA_KIMI_MODEL", default="kimi-k3.1-pro",
                 base_url="https://api.moonshot.ai/v1"),
}


def available_providers() -> list[str]:
    return [p for p, c in PROVIDERS.items() if os.environ.get(c["key"])]


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Turn:
    text: str
    tool_calls: list = field(default_factory=list)
    stop: str = "end"                 # end | tool_use | refusal
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeBackend:
    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(timeout=120, max_retries=1)
        self.model = model or os.environ.get("LASA_CLAUDE_MODEL", PROVIDERS["claude"]["default"])

    def start(self, question, history):
        return list(history or []) + [{"role": "user", "content": question}]

    def turn(self, system, tools, messages) -> Turn:
        r = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system, tools=tools, messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if r.stop_reason == "refusal":
            return Turn("", stop="refusal")
        messages.append({"role": "assistant", "content": r.content})
        calls = [ToolCall(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in r.content if b.type == "text").strip()
        stop = "tool_use" if r.stop_reason in ("tool_use", "pause_turn") else "end"
        return Turn(text, calls, stop, r.usage.input_tokens, r.usage.output_tokens)

    def add_results(self, messages, results):
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(out, default=str),
             **({"is_error": True} if "error" in out else {})} for c, out in results]})


class OpenAICompatBackend:
    """DeepSeek and Kimi both expose an OpenAI-compatible Chat Completions API."""

    def __init__(self, provider: str, model: str | None = None):
        from openai import OpenAI
        cfg = PROVIDERS[provider]
        self.provider = provider
        self.client = OpenAI(api_key=os.environ.get(cfg["key"]), base_url=cfg["base_url"],
                             timeout=120, max_retries=1)
        self.model = model or os.environ.get(cfg["model_env"], cfg["default"])

    @staticmethod
    def _tools(tools):
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]

    def start(self, question, history):
        return [m for m in (history or []) if isinstance(m.get("content"), str)] + \
               [{"role": "user", "content": question}]

    def turn(self, system, tools, messages) -> Turn:
        kw = dict(model=self.model, max_tokens=16000, tools=self._tools(tools),
                  messages=[{"role": "system", "content": system}] + messages,
                  reasoning_effort="high")          # both providers accept low/high/max
        r = self.client.chat.completions.create(**kw)
        msg = r.choices[0].message
        entry = {"role": "assistant", "content": msg.content or ""}
        # Both providers REQUIRE reasoning_content to be passed back in tool loops (else 400).
        rc = getattr(msg, "reasoning_content", None)
        if rc is not None:
            entry["reasoning_content"] = rc
        calls = []
        if msg.tool_calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"__invalid_json__": tc.function.arguments}
                calls.append(ToolCall(tc.id, tc.function.name, args))
        messages.append(entry)
        u = r.usage
        return Turn((msg.content or "").strip(), calls, "tool_use" if calls else "end",
                    getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)

    def add_results(self, messages, results):
        for c, out in results:
            messages.append({"role": "tool", "tool_call_id": c.id, "name": c.name,
                             "content": json.dumps(out, default=str)})


def make_backend(provider: str | None = None, model: str | None = None):
    provider = (provider or os.environ.get("LASA_PROVIDER", "kimi")).lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from {list(PROVIDERS)}.")
    if not os.environ.get(PROVIDERS[provider]["key"]):
        raise RuntimeError(f"Set {PROVIDERS[provider]['key']} to use {provider}.")
    return ClaudeBackend(model) if provider == "claude" else OpenAICompatBackend(provider, model)


def cost_usd(model: str, tin: int, tout: int):
    p = PRICES.get(model)
    if not p or p[0] is None:
        return None
    return round(tin / 1e6 * p[0] + tout / 1e6 * p[1], 4)
