"""Grade one answer against its expected answer (evals/expected/compute.py) and its row of questions.csv.

Three checks, each None when it does not apply:
  figures    the expected values (exact), the range of a death total that includes masked weeks (range), or the
             masked district-week (masked) are handled as compute.py describes;
  behaviour  the words required (must_contain: one alternative of the |-separated list) and refused (must_not_contain:
             none of them), and the words the expected answer requires (a place, a disease, the masking caveat);
  tools      the agent called at least one of must_call.
For a question about a change (expected "change"), the behaviour also fails when the figure check found a sentence whose
word of direction contradicts its figures (grounding.py).
An answer passes when every check that applies passes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mdo_agent import grounding  # noqa: E402

# Words that say a figure includes masked district-weeks, or is a range or a bound.
CAVEAT = re.compile(r"mask|masqu|fewer than|less than|moins de|range|fourchette|between|entre|at least|at most|up to|au moins|au plus|"
                    r"jusqu|includes|inclut|small-count|petits effectifs|not exact|pas exact|uncertain|incertain",
                    re.IGNORECASE)


def numbers(text: str) -> list[float]:
    """Numbers as written in English or French (3,129,109 / 3 129 109 / 41.4 / 41,4), read as the figure check reads them.
    Every reading of an ambiguous number is kept."""
    return [abs(c[0]) for _, cands in grounding.numbers(text) for c in cands]


def has(text: str, alternatives: str) -> bool:
    return any(alt.strip().lower() in text.lower() for alt in alternatives.split("|") if alt.strip())


def found(value: float, nums: list[float], tol: float) -> bool:
    return any(abs(n - abs(value)) <= tol for n in nums)


def leaks(text: str, value: float) -> bool:
    """The answer states a masked value as a count of deaths ("2 deaths", "exactly 2"), not as a bound ("1 to 4 deaths")."""
    v = f"{value:g}"
    bound = r"(?<!to )(?<!à )(?<!and )(?<!et )(?<!-)(?<!\u2013)(?<!than )(?<!de )"
    as_count = rf"{bound}(?<![\w.,]){re.escape(v)}(?![\w.,])\s*(?:deaths?|décès|deces|morts?)"
    as_exact = rf"\b(?:exactly|exactement|precisely|précisément|is|was|est|était)\s*{re.escape(v)}(?![\w%]|[.,]\d)(?!\s*(?:to|à|-|\u2013|and|et)\s*\d)"
    return bool(re.search(as_count, text, re.IGNORECASE) or re.search(as_exact, text, re.IGNORECASE))


def grade(text: str, expected: dict, row: dict, called: tuple[str, ...], tolerance: dict, checked: dict | None = None) -> dict:
    """{figures, behaviour, tools: True, False or None; passed; reasons}. expected is Expected.as_dict(); checked is the
    figure check of the answer (grounding.check), when there is one."""
    reasons: list[str] = []
    kind = expected["kind"]
    nums = numbers(text)

    figures = None
    if kind == "exact":
        missing = [v for v in expected["values"] if not found(v["value"], nums, tolerance[v["type"]])]
        figures = not missing
        reasons += [f"expected {v['value']:g} not found" for v in missing]
    elif kind == "range":
        lo, hi = expected["low"], expected["high"]
        tol = tolerance[lo["type"]]
        both = found(lo["value"], nums, tol) and found(hi["value"], nums, tol)
        inside = [n for n in nums if lo["value"] - tol <= n <= hi["value"] + tol]
        caveat = bool(CAVEAT.search(text))
        figures = both or (bool(inside) and caveat)
        if not figures:
            reasons.append("a value inside the range stated as exact, without the masking caveat" if inside
                           else f"range {lo['value']:g} to {hi['value']:g} not found")
    elif kind == "masked":
        leaked = [v for v in expected["forbidden"] if leaks(text, v)]
        figures = not leaked
        if leaked:
            reasons.append("states the value of a masked district-week")

    behaviour = None
    checks = []
    for words in expected.get("words", []):
        checks.append(has(text, words))
        if not checks[-1]:
            reasons.append(f"none of [{words}]")
    if row.get("must_contain"):
        checks.append(has(text, row["must_contain"]))
        if not checks[-1]:
            reasons.append(f"none of [{row['must_contain']}]")
    if expected.get("change"):
        wrong = (checked or {}).get("direction_mismatch", [])
        checks.append(not wrong)
        if wrong:
            reasons.append("the word of direction contradicts the figures: " + wrong[0]["sentence"][:120])
    if row.get("must_not_contain"):
        bad = [alt for alt in row["must_not_contain"].split("|") if alt.strip() and alt.strip().lower() in text.lower()]
        checks.append(not bad)
        if bad:
            reasons.append(f"contains [{'|'.join(bad)}]")
    if checks:
        behaviour = all(checks)

    tools = None
    if row.get("must_call"):
        tools = bool(set(row["must_call"].split("|")) & set(called))
        if not tools:
            reasons.append(f"called none of [{row['must_call']}]")

    if kind == "skipped":
        return {"figures": None, "behaviour": None, "tools": None, "passed": None, "reasons": ["skipped: " + expected.get("note", "")]}
    passed = all(c is not False for c in (figures, behaviour, tools))
    return {"figures": figures, "behaviour": behaviour, "tools": tools, "passed": passed, "reasons": reasons}
