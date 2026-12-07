"""Ask the MDO Niger assistant from the command line.

    python ask.py "Which regions had the highest meningitis incidence in 2022?"
    python ask.py            # interactive: type questions, 'reset' to start over, 'quit' to leave

Each answer is followed by the cautions of every table behind it, and by the figures that were not found in the tool
results of the question, found only as a value of another unit, or stated in a sentence whose direction (rose, fell)
contradicts them; then by the tables behind it (tool, arguments, period) and the version of the data and of the
assistant. Options: --sources also prints every tool call.
Needs an Anthropic API key (ANTHROPIC_API_KEY) or a profile from `ant auth login`, or another provider configured with
MDO_AGENT_PROVIDER (README.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anthropic  # noqa: E402

from mdo_agent import agreement, llm, provenance, tools  # noqa: E402
from mdo_agent.agent import MODEL, PROVIDER, MdoAgent  # noqa: E402


def show(answer, sources: bool) -> None:
    print("\n" + answer.text + "\n")
    if answer.caveats:
        print("Cautions:")
        for c in answer.caveats:
            print(f"  - {c}")
        print()
    g = answer.grounding
    if g["unverified"]:
        print("Not found in the tool results of this question, check before use: " + ", ".join(g["unverified"]))
    if g.get("from_documents"):
        print("From the reference documents, attributed to them, not checked against the tables: " + ", ".join(g["from_documents"]))
    if g["from_question"]:
        print("From the question, not checked: " + ", ".join(g["from_question"]))
    if g.get("unit_mismatch"):
        print("Found only as a value of another unit, check before use: " + ", ".join(g["unit_mismatch"]))
    for d in g.get("direction_mismatch", []):
        print(f"The direction does not match the figures ({d['from']} to {d['to']} is not a {d['says']}), check before use: \"{d['sentence']}\"")
    if g.get("corrected"):
        print("The answer was rewritten once after the check found a contradiction with the tool results.")
    if g["unverified"] or g["from_question"] or g.get("unit_mismatch") or g.get("direction_mismatch"):
        print()
    elif g["checked"] or g.get("skipped"):
        extra = "".join([f"; unit not checked for {g['unit_not_checked']}" if g.get("unit_not_checked") else "",
                         f"; {g['directions_checked']} change(s) checked for direction" if g.get("directions_checked") else ""])
        print(f"All {g['checked'] - len(g.get('from_documents', []))} figures checked were found in the tool results; {g.get('skipped', 0)} not checked "
              f"(years, small whole numbers, units){extra}.\n")
    # Where the answer comes from: each table behind it (tool, arguments, period), and the version of the data and code.
    tables = [c for c in answer.tool_calls if c.get("result_id")]
    if tables:
        print("Tables behind this answer:")
        for c in tables:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            print(f"  - {c['result_id']} {c['tool']}({args}): {c.get('period', 'not stated')}")
    cited = [d for d in getattr(answer, "documents", []) if d.get("cited")]
    if cited:
        print("Documents cited:")
        for d in cited:
            print(f"  - {d['title']}, {d['organisation']}, {d['year']}, p. {d['page']}" + (f": {d['url']}" if d.get("url") else ""))
    if getattr(answer, "provenance", None):
        print(provenance.describe(answer.provenance))
    if tables or getattr(answer, "provenance", None):
        print()
    if sources and answer.tool_calls:
        print("Sources (every tool call):")
        for c in answer.tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            print(f"  - {c['tool']}({args})")
    print(f"[{PROVIDER}: {MODEL} ·{answer.input_tokens:,} input / {answer.output_tokens:,} output tokens]\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="*", help="question; omit for interactive mode")
    p.add_argument("--sources", action="store_true", help="also print every tool call behind each answer")
    a = p.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accented names on the Windows console
    if not (tools.DATA / "annual.csv").exists():
        print(f"Agent data not found in {tools.DATA}. Run first: python build_agent_data.py")
        return 1
    try:
        agent = MdoAgent()
    except anthropic.AnthropicError as e:
        print(f"Could not create the API client: {e}\nSet ANTHROPIC_API_KEY or run `ant auth login`.")
        return 1
    except (agreement.AgreementError, llm.ProviderError) as e:
        print(e)
        return 1

    def run(q: str) -> None:
        try:
            show(agent.ask(q), a.sources)
        except anthropic.AuthenticationError:
            print("Authentication failed: check ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            print("Rate limited: wait a minute and ask again.")
        except anthropic.APIConnectionError:
            print("Network error: check the internet connection.")
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code}: {e.message}")
        except llm.ProviderError as e:
            print(e)
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            print("No API credentials found. Set ANTHROPIC_API_KEY (see README.md) or run `ant auth login`.")

    if a.question:
        run(" ".join(a.question))
        return 0
    print("MDO Niger assistant. Type a question; 'reset' clears the conversation, 'quit' exits.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if q.lower() in ("quit", "exit", "q"):
            return 0
        if q.lower() == "reset":
            agent.reset()
            print("Conversation cleared.\n")
        elif q:
            run(q)


if __name__ == "__main__":
    sys.exit(main())
