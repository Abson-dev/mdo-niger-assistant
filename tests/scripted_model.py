"""A stand-in for the Anthropic client: it replies with scripted tool calls, which the agent's own loop runs through
its real tools, so the tests exercise the whole loop (tools, results, publishing, streaming) with no API key. It says
nothing about how the real model would choose; the evals (evals/run_evals.py) do that."""
from types import SimpleNamespace as NS

# How the agent's correction request begins (mdo_agent/agent.py, CORRECT).
CORRECTION = "The automatic check of your answer"


def text(s):
    return NS(type="text", text=s)


def usage():
    return NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)


class ScriptedClient:
    """script = a list of steps; a step is [(tool name, arguments), ...], one reply of the model; `answer` is the final
    text. Each new question starts the script again. calls holds the arguments of every request, as sent."""

    def __init__(self, script, answer="Done."):
        # answer: the final text, or a list of texts given in turn (the last one repeats): the first answer, then the
        # answer to a correction request of the figure check, which does not start the script again.
        self.script, self.answer = script, answer
        self.calls = []
        self.step = 0
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})
        last = kw["messages"][-1]["content"]
        if isinstance(last, str) and not last.startswith(CORRECTION):  # a new question
            self.step = 0
        if self.step < len(self.script):
            calls = self.script[self.step]
            self.step += 1
            blocks = [NS(type="tool_use", id=f"t{self.step}_{i}", name=name, input=args) for i, (name, args) in enumerate(calls)]
            return NS(content=blocks, stop_reason="tool_use", usage=usage())
        answer = self.answer
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        return NS(content=[text(answer)], stop_reason="end_turn", usage=usage())
