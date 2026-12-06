"""The MDO Niger assistant: Claude with read-only tools over the aggregate tables."""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from . import grounding, results, tools

MODEL = os.environ.get("MDO_AGENT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("MDO_AGENT_EFFORT", "high")
SYSTEM = (Path(__file__).with_name("system_prompt.md")).read_text(encoding="utf-8")


@dataclass
class Answer:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False
    published: dict | None = None
    # The cautions of every tool result of the question, once each: shown whatever the model writes or publishes.
    caveats: list[str] = field(default_factory=list)
    # Which figures of the answer were found in the tool results of the question (grounding.check).
    grounding: dict = field(default_factory=grounding.empty)
    # Of input_tokens (which counts every input token), those read from or written to the prompt cache: the evals price them apart.
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


class MdoAgent:
    """Multi-turn assistant. Each question runs a tool loop; earlier questions and answers are kept as conversation
    history so follow-ups ("and in Zinder?") work."""

    def __init__(self, client: anthropic.Anthropic | None = None, max_iterations: int | None = None):
        # A stalled request must not outlive the time allowed for a question.
        self.client = client or anthropic.Anthropic(timeout=tools.LIMITS["seconds_per_question"], max_retries=1)
        self.max_iterations = max_iterations or tools.LIMITS["max_tool_rounds"]
        self.history: list[dict] = []

    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        tools.begin_question(on_event)
        deadline = time.monotonic() + tools.LIMITS["seconds_per_question"]
        messages = self.history + [{"role": "user", "content": question}]
        runner = self.client.beta.messages.tool_runner(
            model=MODEL,
            max_tokens=16000,
            # The fixed system prompt (and the tool definitions before it) is cached across questions.
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            tools=tools.TOOLS,
            messages=messages,
            output_config={"effort": EFFORT},
            # If the model declines a request, the API retries it on a fallback model automatically.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            max_iterations=self.max_iterations,
        )
        last, n_in, n_out, n_read, n_write, timed_out = None, 0, 0, 0, 0, False
        for message in runner:
            last = message
            n_read += message.usage.cache_read_input_tokens or 0
            n_write += message.usage.cache_creation_input_tokens or 0
            n_in += message.usage.input_tokens + (message.usage.cache_read_input_tokens or 0) + (message.usage.cache_creation_input_tokens or 0)
            n_out += message.usage.output_tokens
            if time.monotonic() > deadline:
                timed_out = True
                break

        if last is None:
            return Answer("No response from the model.")
        if last.stop_reason == "refusal":
            text = "The model declined this request."
            refused = True
        else:
            text = "\n".join(b.text for b in last.content if b.type == "text").strip()
            refused = False
            if last.stop_reason == "max_tokens":
                text += "\n\n[Answer cut off at the token limit.]"
            elif timed_out or last.stop_reason == "tool_use":
                # A question that uses up its time or its tool rounds says so rather than end on nothing.
                text = (text + "\n\n[Stopped at the limit for one question: narrow it and ask again.]").strip()
        # Every figure must come from this question's tool results. Neither the question, the earlier turns (sent back
        # by the browser), nor the instructions count as sources.
        checked = grounding.empty()
        if text and not refused:
            checked = grounding.check(text, list(tools.OUTPUTS), question)
        # Keep only the question and the final answer in the history (append-only).
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text or "(no text)"}]
        published = tools.PUBLISHED[0] if tools.PUBLISHED else results.default_publication(tools.RESULTS, tools.LIMITS, tools.regions())
        return Answer(text, list(tools.TRACE), n_in, n_out, refused, published, list(tools.CAVEATS), checked, n_read, n_write)

    def reset(self) -> None:
        self.history.clear()
