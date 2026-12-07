"""The MDO Niger assistant: a model with read-only tools over the aggregate tables.

The model is reached through the provider layer (llm.py): the Anthropic API by default, or an OpenAI-compatible
server such as a local model. The tool loop is written here, with the same limits for every provider: at most
max_tool_rounds replies from the model per question, seconds_per_question in all, both in limits.json.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import agreement, grounding, llm, results, tools

SETTINGS = llm.settings_from_env(tools.LIMITS["seconds_per_question"])
PROVIDER = SETTINGS.provider
MODEL = SETTINGS.model
EFFORT = SETTINGS.effort
SYSTEM = (Path(__file__).with_name("system_prompt.md")).read_text(encoding="utf-8")
MAX_TOKENS = 16000
# Sent once to the model when the check of its answer finds a stated change or a unit that contradicts the tool results.
CORRECT = ("The automatic check of your answer found a contradiction with the tool results: {problems} Write your whole "
           "answer again, with each of these sentences corrected from the tool results above, or the claim removed. "
           "Call no tool.")
# The trace entry of a correction round: shown with the tool calls, so the reader sees that it happened.
CORRECTION = "figure_check_correction"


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
    # Which figures of the answer were found in the tool results of the question (grounding.check). "corrected": the
    # model rewrote its answer once after the check found a direction or unit mismatch.
    grounding: dict = field(default_factory=grounding.empty)
    # Where the answer comes from: version of the tables (mode, build date, fingerprint of the project's outputs) and of
    # the assistant (mdo_agent/provenance.py). Each entry of tool_calls carries its result id and period.
    provenance: dict = field(default_factory=dict)
    # Of input_tokens (which counts every input token), those read from or written to the prompt cache: the evals price them apart.
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    # The passages of reference documents returned in this question, one per document and page, each marked cited when
    # the answer refers to it (documents.cited): title, organisation, year, page, link to the source.
    documents: list[dict] = field(default_factory=list)


def tool_specs() -> list[dict]:
    """The tool definitions as the model receives them: name, description and JSON schema of the arguments."""
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools.TOOLS]


def run_tool(call: llm.ToolCall) -> tuple[str, bool]:
    """(result text, is an error). A wrong argument comes back from the tool as text it can act on; arguments that do
    not fit the tool's schema, or that could not be read, come back as an error, as the SDK's tool runner did."""
    if call.error:
        return call.error, True
    tool = {t.name: t for t in tools.TOOLS}.get(call.name)
    if tool is None:
        return f"Unknown tool '{call.name}'. The tools are: {', '.join(t.name for t in tools.TOOLS)}.", True
    try:
        return tool.call(call.input), False
    except Exception as e:  # shown to the model, which can correct the call
        return f"Error: {e!r}", True


class MdoAgent:
    """Multi-turn assistant. Each question runs a tool loop; earlier questions and answers are kept as conversation
    history so follow-ups ("and in Zinder?") work."""

    def __init__(self, client=None, max_iterations: int | None = None, provider: llm.Provider | None = None):
        # client: an Anthropic client to use as is (tests, the evals' dry run). A stalled request must not outlive the
        # time allowed for a question: the provider's timeout is seconds_per_question unless MDO_AGENT_TIMEOUT says less.
        self.provider = provider or llm.make(SETTINGS, client)
        # Real tables go only to a provider the data-sharing agreement allows.
        agreement.require_provider(tools.DATA, self.provider.name, self.provider.base_url)
        self.client = client
        self.max_iterations = max_iterations or tools.LIMITS["max_tool_rounds"]
        self.history: list[dict] = []

    def ask(self, question: str, on_event: Callable[[dict], None] | None = None) -> Answer:
        tools.begin_question(on_event)
        deadline = time.monotonic() + tools.LIMITS["seconds_per_question"]
        messages = self.history + [{"role": "user", "content": question}]
        specs = tool_specs()
        last, usage, timed_out, rounds = None, llm.Usage(), False, 0
        # The loop of the SDK's tool runner, with the same limits: at most max_iterations replies; the tools of a reply
        # run only if the time is not up; a reply that asks for no tool ends the question.
        while rounds < self.max_iterations:
            reply = self.provider.complete(SYSTEM, messages, specs, MAX_TOKENS)
            rounds += 1
            last = reply
            for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
                setattr(usage, k, getattr(usage, k) + getattr(reply.usage, k))
            if time.monotonic() > deadline:
                timed_out = True
                break
            if reply.stop_reason == "pause_turn":  # the server has not finished the turn: send it back as it is
                messages = messages + self.provider.assistant_turn(reply)
                continue
            if reply.stop_reason != "tool_use" or not reply.tool_calls:
                break
            outputs = [(call, *run_tool(call)) for call in reply.tool_calls]
            messages = messages + self.provider.assistant_turn(reply) + self.provider.tool_results(outputs)

        if last is None:
            return Answer("No response from the model.")
        if last.stop_reason == "refusal":
            text = "The model declined this request."
            refused = True
        else:
            text = last.text.strip()
            refused = False
            if last.stop_reason == "max_tokens":
                text += "\n\n[Answer cut off at the token limit.]"
            elif timed_out or last.stop_reason == "tool_use":
                # A question that uses up its time or its tool rounds says so rather than end on nothing.
                text = (text + "\n\n[Stopped at the limit for one question: narrow it and ask again.]").strip()
        # Every figure must come from this question's tool results. Neither the question, the earlier turns (sent back
        # by the browser), nor the instructions count as sources; a figure found only in the reference documents'
        # passages is shown apart, as the documents' own.
        checked = grounding.empty()
        if text and not refused:
            checked = grounding.check(text, list(tools.OUTPUTS), question, list(tools.DOC_OUTPUTS))
            # A stated change or a unit that contradicts the tool results: the model corrects its answer, once, if the
            # question has a model call and time left. The check shown is that of the answer kept.
            fix = grounding.problems(checked)
            if fix and last.stop_reason == "end_turn" and not timed_out and rounds < self.max_iterations and time.monotonic() < deadline:
                rounds += 1
                corrected = self._correct(messages, text, fix, specs, deadline, usage)
                tools.TRACE.append({"tool": CORRECTION, "args": {"flagged": len(fix), "applied": corrected is not None}})
                for f in tools.ON_EVENT:
                    f({"type": "tool", "n": len(tools.TRACE), **tools.TRACE[-1]})
                if corrected:
                    text = corrected
                    checked = {**grounding.check(text, list(tools.OUTPUTS), question, list(tools.DOC_OUTPUTS)), "corrected": True}
        # Keep only the question and the final answer in the history (append-only).
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text or "(no text)"}]
        published = tools.PUBLISHED[0] if tools.PUBLISHED else results.default_publication(tools.RESULTS, tools.LIMITS, tools.regions())
        return Answer(text, list(tools.TRACE), usage.input_tokens, usage.output_tokens, refused, published, list(tools.CAVEATS), checked,
                      tools.answer_provenance(), usage.cache_read_tokens, usage.cache_creation_tokens, tools.cited_documents(text))

    def _correct(self, messages: list[dict], text: str, fix: list[str], specs: list[dict], deadline: float, usage: llm.Usage) -> str | None:
        """Ask the model once to correct the sentences the check found wrong. Returns the new answer, or None when the
        model gives no plain answer in time (a tool call, an error, the time up): the first answer is then kept, with
        its check."""
        ask = messages + [{"role": "assistant", "content": text}, {"role": "user", "content": CORRECT.format(problems=" ".join(fix))}]
        try:
            reply = self.provider.complete(SYSTEM, ask, specs, MAX_TOKENS)
        except Exception:  # the first answer and its check still stand
            return None
        for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
            setattr(usage, k, getattr(usage, k) + getattr(reply.usage, k))
        new = (reply.text or "").strip()
        return new if reply.stop_reason == "end_turn" and new and time.monotonic() <= deadline else None

    def reset(self) -> None:
        self.history.clear()
