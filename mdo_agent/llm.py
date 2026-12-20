"""The model provider layer: one call that sends the instructions, the conversation and the tool definitions to a model
and returns a normalized reply, so that the provider can change, or a local model be used, without touching the agent.

Two providers:
  anthropic          the Anthropic API through its SDK, as before (the default; nothing changes unless configured).
  openai_compatible  Chat Completions with tools over HTTP, to a configurable base URL: a local server such as Ollama,
                     llama.cpp server or vLLM. No local model has been tested yet: answer quality with one is unknown
                     until the evaluation (evals/) is run with it.

Configuration, by environment variables (README.md):
  MDO_AGENT_PROVIDER       anthropic (default) or openai_compatible
  MDO_AGENT_MODEL          the model id; default claude-opus-5-5 for anthropic, required for openai_compatible
  MDO_AGENT_BASE_URL       the server's address; required for openai_compatible (e.g. http://127.0.0.1:11434/v1)
  MDO_AGENT_API_KEY_ENV    the NAME of the variable that holds the key (default ANTHROPIC_API_KEY for anthropic, none
                           for openai_compatible: most local servers need no key)
  MDO_AGENT_TIMEOUT        seconds allowed for one request (default: seconds_per_question in limits.json)
  MDO_AGENT_EFFORT         anthropic only, as before

When real data are used, the data-sharing agreement must allow the provider (agreement.check_provider).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

PROVIDERS = ("anthropic", "openai_compatible")
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"


class ProviderError(RuntimeError):
    """A provider that cannot be configured or reached: the message says what to do."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict
    # Set when the model's arguments could not be read (not JSON, not an object): the call is not run, and the error
    # goes back to the model as the tool's result so it can correct itself.
    error: str = ""


@dataclass
class Usage:
    input_tokens: int = 0  # every input token, the cached ones included
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    # end_turn, tool_use, max_tokens, refusal, pause_turn, or the provider's own value for anything else
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    # The provider's own form of the reply, sent back as the assistant's turn of the conversation.
    raw: Any = None


class Provider(Protocol):
    name: str
    model: str
    base_url: str

    def complete(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply: ...

    def assistant_turn(self, reply: Reply) -> list[dict]: ...

    def tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]: ...


@dataclass
class Settings:
    provider: str = "anthropic"
    model: str = DEFAULT_ANTHROPIC_MODEL
    base_url: str = ""
    api_key_env: str = "ANTHROPIC_API_KEY"
    timeout: float = 180.0
    effort: str = "high"


def settings_from_env(default_timeout: float, env: dict | None = None) -> Settings:
    env = os.environ if env is None else env
    provider = env.get("MDO_AGENT_PROVIDER", "anthropic").strip().lower() or "anthropic"
    if provider not in PROVIDERS:
        raise ProviderError(f"MDO_AGENT_PROVIDER must be {' or '.join(PROVIDERS)}; got '{provider}'.")
    anthropic_default = provider == "anthropic"
    model = env.get("MDO_AGENT_MODEL", "").strip() or (DEFAULT_ANTHROPIC_MODEL if anthropic_default else "")
    base_url = env.get("MDO_AGENT_BASE_URL", "").strip()
    if not anthropic_default and not model:
        raise ProviderError("MDO_AGENT_MODEL must name the model served at MDO_AGENT_BASE_URL.")
    if not anthropic_default and not base_url:
        raise ProviderError("MDO_AGENT_BASE_URL must give the server's address, e.g. http://127.0.0.1:11434/v1.")
    key_env = env.get("MDO_AGENT_API_KEY_ENV", "ANTHROPIC_API_KEY" if anthropic_default else "").strip()
    try:
        timeout = float(env.get("MDO_AGENT_TIMEOUT", "") or default_timeout)
    except ValueError as e:
        raise ProviderError("MDO_AGENT_TIMEOUT must be a number of seconds.") from e
    return Settings(provider, model, base_url, key_env, timeout, env.get("MDO_AGENT_EFFORT", "high"))


def host(base_url: str) -> str:
    return (urlparse(base_url).hostname or "").lower()


def make(settings: Settings, client: Any = None) -> Provider:
    """The provider the settings describe. client: an Anthropic client to use as is (tests, the eval's dry run)."""
    if settings.provider == "anthropic":
        return AnthropicProvider(settings, client)
    return OpenAICompatibleProvider(settings, client)


# ---- Anthropic --------------------------------------------------------------------------------------------------

class AnthropicProvider:
    """The Anthropic Messages API, with the same request as before: the fixed instructions cached across questions,
    the effort setting, and the server-side fallback when the model declines."""

    name = "anthropic"

    def __init__(self, settings: Settings, client: Any = None):
        self.model, self.base_url, self.effort = settings.model, settings.base_url, settings.effort
        if client is None:
            import anthropic

            kw: dict = {"timeout": settings.timeout, "max_retries": 1}
            if settings.base_url:
                kw["base_url"] = settings.base_url
            if settings.api_key_env and settings.api_key_env != "ANTHROPIC_API_KEY":
                kw["api_key"] = os.environ.get(settings.api_key_env) or None
            client = anthropic.Anthropic(**kw)
        self.client = client

    def complete(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply:
        m = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            # The fixed system prompt (and the tool definitions before it) is cached across questions.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=tools,
            messages=messages,
            output_config={"effort": self.effort},
            # The whole request is cached too, not only the instructions: each round of the tool loop sends the
            # earlier rounds again, and they are then read from the cache (0.05 times the input price on Opus 5.5).
            cache_control={"type": "ephemeral"},
            # Thinking is always on for Claude Opus 5.5. A thinking block the API cannot match to this conversation,
            # such as one the fallback model wrote after a refusal, is dropped instead of failing the request.
            thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            # If the model declines a request, the API retries it on a fallback model automatically.
            betas=["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"],
            fallbacks="default",
        )
        u = m.usage
        read, write = getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0
        calls = [ToolCall(b.id, b.name, dict(b.input or {})) for b in m.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in m.content if b.type == "text")
        return Reply(text, calls, m.stop_reason or "", Usage(u.input_tokens + read + write, u.output_tokens, read, write), m.content)

    def assistant_turn(self, reply: Reply) -> list[dict]:
        return [{"role": "assistant", "content": reply.raw}]

    def tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]:
        blocks = []
        for call, content, error in results:
            block = {"type": "tool_result", "tool_use_id": call.id, "content": content}
            if error:
                block["is_error"] = True
            blocks.append(block)
        return [{"role": "user", "content": blocks}]


# ---- OpenAI-compatible Chat Completions (local servers) -------------------------------------------------------------

FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use", "length": "max_tokens", "content_filter": "refusal"}


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions with tools, as Ollama, llama.cpp server and vLLM accept it."""

    name = "openai_compatible"

    def __init__(self, settings: Settings, http: Any = None):
        import httpx

        self.model, self.base_url = settings.model, settings.base_url.rstrip("/")
        self.timeout = settings.timeout
        headers = {"content-type": "application/json"}
        if settings.api_key_env:
            key = os.environ.get(settings.api_key_env, "")
            if not key:
                raise ProviderError(f"{settings.api_key_env} is empty: set it, or leave MDO_AGENT_API_KEY_ENV empty for a server without a key.")
            headers["authorization"] = f"Bearer {key}"
        self.http = http or httpx.Client(timeout=settings.timeout, headers=headers)
        if http is not None:
            self.http.headers.update(headers)
        self._httpx = httpx

    @staticmethod
    def tool_specs(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}}
                for t in tools]

    def complete(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Reply:
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, *messages], "tools": self.tool_specs(tools),
                "tool_choice": "auto", "max_tokens": max_tokens}
        try:
            r = self.http.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
        except self._httpx.TimeoutException as e:
            raise ProviderError(f"The model server at {self.base_url} did not answer within {self.timeout:g} seconds.") from e
        except self._httpx.HTTPError as e:
            raise ProviderError(f"Could not reach the model server at {self.base_url}: {type(e).__name__}.") from e
        if r.status_code >= 400:
            raise ProviderError(f"The model server at {self.base_url} answered {r.status_code}: {r.text[:300]}")
        try:
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"The model server at {self.base_url} sent a reply that is not a chat completion.") from e
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") or {}
            call = ToolCall(c.get("id") or f"call_{i}", fn.get("name", ""), {})
            args = fn.get("arguments")
            try:
                parsed = json.loads(args) if isinstance(args, str) else args if args is not None else {}
                if not isinstance(parsed, dict):
                    raise ValueError("not an object")
                call.input = parsed
            except ValueError:
                call.error = "The arguments of this call are not a JSON object: call the tool again with valid JSON arguments."
            calls.append(call)
        u = data.get("usage") or {}
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        stop = FINISH.get(choice.get("finish_reason") or "", choice.get("finish_reason") or "")
        if calls and stop == "end_turn":  # some servers say stop while asking for tools
            stop = "tool_use"
        raw = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            raw["tool_calls"] = msg["tool_calls"]
        return Reply(msg.get("content") or "", calls, stop, Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), int(cached), 0), raw)

    def assistant_turn(self, reply: Reply) -> list[dict]:
        return [reply.raw]

    def tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]:
        return [{"role": "tool", "tool_call_id": call.id, "content": content} for call, content, _ in results]
