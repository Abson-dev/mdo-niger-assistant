"""Check that every figure in an answer comes from the tool results of the question.

Adapted from wfp_agent/grounding.py of wfp-chad-data-assistant, which follows IFPRI's RIAPA-AI (Discussion Paper 2424,
2026): the model's narrative must rest only on numbers the deterministic tools produced. After the model has written
its answer, this module extracts every number the answer states and looks for it, at the precision the answer gives,
among the numbers of this question's tool outputs and of the fixed texts the server gives the model (the instructions
and the tool descriptions).

Two differences with the WFP version:
- The question is not a source. A number found only in the question is reported apart, "from the question, not
  checked": a user can write any figure, and the model must not pass it on as a result.
- The earlier turns are not sources either: the browser sends them back with each question, so they can say anything.
  A follow-up that repeats an earlier figure without calling a tool again gets it reported as not found.

A number not found is reported to the reader. It is a warning, not a proof: a number can be found by chance, and the
check cannot tell whether a found number is used in the right place.

Not checked: whole numbers from 0 to 12 (counts, ranks, months), years (1990 to 2035), dates, and numbers that are
part of a name (R1, t03, hhh4).
"""
from __future__ import annotations

import bisect
import re

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?\b")
# French thousands separators: a space, no-break or narrow no-break space before a group of exactly 3 digits.
THOUSANDS_SPACE = re.compile("(?<=\\d)[   ](?=\\d{3}(?!\\d))")
NUMBER = re.compile(
    r"(?<![\w.,])(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:(?P<sep>[.,])(?P<dec>\d+))?(?![\w])"
    r"(?:\s*(?P<scale>milliards?|billions?|bn|millions?|mn|M)\b)?"
)
PLAIN = re.compile(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SCALES = {"milliard": 1e9, "milliards": 1e9, "billion": 1e9, "billions": 1e9, "bn": 1e9,
          "million": 1e6, "millions": 1e6, "mn": 1e6, "M": 1e6}


def empty() -> dict:
    return {"checked": 0, "unverified": [], "from_question": [], "ok": True}


def _candidates(m: re.Match) -> list[tuple[float, float]]:
    """The values a written number can mean, each with the rounding tolerance of how it is written.
    "3,129" may be 3129 or (in French) 3.129; both are tried."""
    whole, sep, dec = m["int"], m["sep"], m["dec"]
    scale = SCALES.get(m["scale"] or "", 1.0)
    out = []
    if "," in whole:  # 3,129 or 1,234,567: thousands, or a French decimal when there is one comma
        out.append((float(whole.replace(",", "")), 0.5))
        if whole.count(",") == 1 and not sep:
            a, b = whole.split(",")
            out.append((float(f"{a}.{b}"), 0.5 * 10 ** -len(b)))
    else:
        out.append((float(whole), 0.5))
    if sep and dec:
        base = float(whole.replace(",", ""))
        out = [(float(f"{int(base)}.{dec}"), 0.5 * 10 ** -len(dec))]
        if sep == "," and len(dec) == 3 and "," not in whole:  # 3,129 written with a decimal comma or thousands
            out.append((float(whole + dec), 0.5))
    return [(v * scale, tol * scale) for v, tol in out]


def numbers(text: str) -> list[tuple[str, list[tuple[float, float]]]]:
    """Each number as written, with the values it can mean: 3,129,109 / 3 129 109 / 41.4 / 41,4 / 2.7 million."""
    text = THOUSANDS_SPACE.sub("", DATE.sub(" ", text or ""))
    return [(m.group(0).strip(), _candidates(m)) for m in NUMBER.finditer(text)]


def _ignored(cands: list[tuple[float, float]]) -> bool:
    v, tol = cands[0]
    is_whole = tol >= 0.5 and v == int(v)
    return is_whole and (0 <= v <= 12 or 1990 <= v <= 2035)


class Sources:
    """The numbers an answer may state, sorted for fast lookup."""

    def __init__(self, texts: list[str]):
        vals = set()
        for t in texts:
            # Prose ("100,000 population") and CSV cells ("2022,Zinder,3129,41,12.37"), read both ways.
            for _, cands in numbers(t):
                vals.update(abs(v) for v, _ in cands)
            vals.update(abs(float(x)) for x in PLAIN.findall(t or ""))
        self.values = sorted(vals)

    def has(self, value: float, tol: float) -> bool:
        value = abs(value)
        i = bisect.bisect_left(self.values, value - tol - 1e-9)
        return i < len(self.values) and self.values[i] <= value + tol + 1e-9


def check(answer: str, sources: list[str], question: str = "") -> dict:
    """{checked: numbers looked for, unverified: those found nowhere, from_question: those found only in the question
    (both as written), ok: none of either}."""
    src, asked = Sources(sources), Sources([question])
    out = empty()
    for written, cands in numbers(answer):
        if _ignored(cands):
            continue
        out["checked"] += 1
        if any(src.has(v, tol) for v, tol in cands):
            continue
        bucket = out["from_question"] if any(asked.has(v, tol) for v, tol in cands) else out["unverified"]
        if written not in bucket:
            bucket.append(written)
    out["ok"] = not out["unverified"] and not out["from_question"]
    return out
