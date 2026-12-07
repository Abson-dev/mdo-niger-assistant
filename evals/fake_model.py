"""A scripted stand-in for the model, for the dry run of the evaluation.

The real Anthropic SDK talks to a fake API through a mock HTTP transport, so the agent runs exactly as with the real
model: its own tool loop through the Anthropic provider (mdo_agent/llm.py), the real tools on the demo tables, the figure check, the cautions. For each question the script
asks for the tool calls written in questions.csv (dry_run_call), then answers with a text built from the expected
answer. It makes no network call and costs nothing. Its answers say nothing about the real model: a dry run tests the
pipeline (questions, expected values, grading, report), and checks that the values computed independently in
evals/expected/ are the ones the tools give.
"""
from __future__ import annotations

import json

import anthropic
import httpx2

# Invented token counts, so that the cost table has something to show. They are not measurements.
USAGE = {"input_tokens": 1200, "output_tokens": 150, "cache_read_input_tokens": 3000, "cache_creation_input_tokens": 0}


class ScriptedAPI:
    def __init__(self, model: str = "scripted"):
        self.model = model
        self.calls: list[tuple[str, dict]] = []
        self.answer = ""
        self.step = 0
        self.requests = 0

    def plan(self, calls: list[tuple[str, dict]], answer: str) -> None:
        """The tool calls and the final answer of the next question (or turn)."""
        self.calls, self.answer, self.step = list(calls), answer, 0

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests += 1
        last = body["messages"][-1]["content"]
        # A new question starts its script again; a correction request of the figure check (agent.CORRECT) does not.
        if isinstance(last, str) and not last.startswith("The automatic check of your answer"):
            self.step = 0
        if self.step < len(self.calls):
            name, args = self.calls[self.step]
            self.step += 1
            content, stop = [{"type": "tool_use", "id": f"toolu_{self.requests:04d}", "name": name, "input": args}], "tool_use"
        else:
            content, stop = [{"type": "text", "text": self.answer}], "end_turn"
        return httpx2.Response(200, headers={"content-type": "application/json"},
                               json={"id": f"msg_{self.requests:04d}", "type": "message", "role": "assistant", "model": self.model,
                                     "content": content, "stop_reason": stop, "stop_sequence": None, "usage": dict(USAGE)})

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(api_key="dry-run", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(self.handler)))
