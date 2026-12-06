"""Check that every figure in an answer comes from the tool results of the question.

Adapted from wfp_agent/grounding.py of wfp-chad-data-assistant, which follows IFPRI's RIAPA-AI (Discussion Paper 2424,
2026): the model's narrative must rest only on numbers the deterministic tools produced. After the model has written
its answer, this module extracts every number the answer states and looks for it, at the precision the answer gives,
among the numbers of this question's tool outputs. Nothing else is a source:
- not the question: a number found only there is reported apart, "from the question, not checked", because a user
  can write any figure and the model must not pass it on as a result;
- not the earlier turns: the browser sends them back with each question, so they can say anything;
- not the instructions or the tool descriptions, which the model could quote as if they were results.

How a number is read:
- "1,234", "1 234" and "12 345 678" are grouped thousands; a group starts with 1 to 3 digits, so "en 2022 312 décès"
  holds 2022 and 312.
- "12,000" or "4.000" (1 to 3 digits, one separator, 3 digits) is read as thousands. It is read as a decimal only if a
  source writes that number with the same 3 decimals.
- "45.9pp", "2.5M", "1.2bn" and "12 k" are 45.9, 2.5 million, 1.2 billion and 12,000.
- An integer matches a source within 0.5, one decimal within 0.05, and so on: rounded to what is written.
- A whole-number percentage ("12%") matches only percent values of the sources (a cell of a *_pct column, a number
  written with %, or a fraction times 100), not an unrelated count.
- A number written with a minus sign ("-3.2", "−3.2", not the hyphen of "2017-2023" or "COVID-19") must match a
  negative source value. A number written without a sign may match a negative value by its absolute value, because "a
  fall of 3.2 points" is a normal way to write -3.2. Whether words such as rise or fall match the sign is not checked.

Not checked, and counted as such: whole numbers from 0 to 12 (counts, ranks, months) unless directly followed by % or a
count noun (deaths, cases, households, people, children, women, in French or English); years (4 digits without
separator, 1990 to 2035, not followed by a count noun or %); the unit of a rate ("per 100,000"); dates; and numbers
that are part of a name (R1, t03, hhh4), which are not read as numbers at all.

A number not found is reported to the reader. It is a warning, not a proof: a number can be found by chance, and the
check cannot tell whether a found number is used in the right place.
"""
from __future__ import annotations

import bisect
import csv
import re

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?\b")
SPACE = "[   ]"
SCALE_WORDS = "milliards?|billions?|bn|millions?|mn|M|k"
NUMBER = re.compile(
    r"(?P<sign>[-−])?(?<![\w.,])"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d{1,3}(?:" + SPACE + r"\d{3})+(?!\d)|\d+)"
    # A decimal part may be followed by letters ("45.9pp"); a whole number only by a scale or "pp", so that "15th" or
    # "t03" are not read as numbers.
    r"(?:(?P<sep>[.,])(?P<dec>\d+)(?!\d)|(?=\s?(?:" + SCALE_WORDS + r"|pp)\b)|(?!\w))"
    r"(?:\s?(?P<scale>" + SCALE_WORDS + r")\b)?"
)
SCALES = {"milliard": 1e9, "milliards": 1e9, "billion": 1e9, "billions": 1e9, "bn": 1e9,
          "million": 1e6, "millions": 1e6, "mn": 1e6, "M": 1e6, "k": 1e3}
COUNT = re.compile(r"\s*(?:décès|deces|deaths?|cas|cases?|ménages?|menages?|households?|personnes?|people|persons?|"
                   r"enfants?|children|child|femmes?|women|woman)\b", re.IGNORECASE)
PERCENT = re.compile(r"\s*(?:%|pour\s?cent\b|per\s?cent\b)", re.IGNORECASE)
PER = re.compile(r"(?:\bper|\bpour|/)\s*$", re.IGNORECASE)
UNITS = {1e3, 1e4, 1e5, 1e6}
# (value, tolerance, decimals a source must write it with, or None)
Candidate = tuple[float, float, "int | None"]


def empty() -> dict:
    return {"checked": 0, "skipped": 0, "unverified": [], "from_question": [], "ok": True}


def _candidates(m: re.Match) -> list[Candidate]:
    """The values a written number can mean, each with the rounding tolerance of how it is written."""
    whole, sep, dec = m["int"], m["sep"], m["dec"]
    digits = re.sub(r"[,\s  ]", "", whole)
    plain_group = re.fullmatch(r"[1-9]\d{0,2}", whole)
    if sep and dec:
        if len(dec) == 3 and plain_group:  # "4.000", "12,000" with a decimal comma: thousands first
            out = [(float(whole + dec), 0.5, None), (float(f"{whole}.{dec}"), 0.0005, 3)]
        else:
            out = [(float(f"{digits}.{dec}"), 0.5 * 10 ** -len(dec), None)]
    elif re.fullmatch(r"[1-9]\d{0,2},\d{3}", whole):  # "12,000": thousands first
        a, b = whole.split(",")
        out = [(float(a + b), 0.5, None), (float(f"{a}.{b}"), 0.0005, 3)]
    else:
        out = [(float(digits), 0.5, None)]
    scale = SCALES.get(m["scale"] or "", 1.0)
    sign = -1.0 if _negative(m) else 1.0
    return [(sign * v * scale, tol * scale, need) for v, tol, need in out]


def _negative(m: re.Match) -> bool:
    """A minus sign, not the hyphen of a range ("2017-2023", "1 - 4") or of a name ("COVID-19")."""
    if not m["sign"]:
        return False
    before = m.string[:m.start()].rstrip()
    return not before or not (before[-1].isalnum() or before[-1] in ".,)%")


def _matches(text: str) -> list[re.Match]:
    return list(NUMBER.finditer(DATE.sub(lambda d: " " * len(d.group(0)), text or "")))


def numbers(text: str) -> list[tuple[str, list[Candidate]]]:
    """Each number as written, with the values it can mean: 3,129,109 / 3 129 109 / 41.4 / 41,4 / 2.7 million."""
    return [(_written(m), _candidates(m)) for m in _matches(text)]


def _written(m: re.Match) -> str:
    return m.group(0).strip() if _negative(m) else m.group(0).lstrip("-−").strip()


def _skipped(m: re.Match) -> bool:
    """Years, small whole numbers and the unit of a rate are not checked (see the module docstring)."""
    after = m.string[m.end():]
    counted = bool(COUNT.match(after) or PERCENT.match(after))
    value, tol, _ = _candidates(m)[0]
    whole = not m["sep"] and tol >= 0.5 and value == int(value)
    if whole and abs(value) in UNITS and PER.search(m.string[:m.start()]):
        return True
    if re.fullmatch(r"\d{4}", m["int"]) and not (m["sep"] or m["scale"] or _negative(m)) and 1990 <= value <= 2035 and not counted:
        return True
    return whole and not m["scale"] and abs(value) <= 12 and not counted


def _whole_percent(m: re.Match) -> bool:
    return bool(PERCENT.match(m.string[m.end():])) and not m["sep"] and not m["scale"]


class Sources:
    """The numbers an answer may state, sorted for fast lookup: all values, negative values, percent values, and the
    values written with a given number of decimals."""

    def __init__(self, texts: list[str]):
        values, negatives, percents, decimals = set(), set(), set(), set()
        for text in texts:
            for v, places, pct in _source_numbers(text or ""):
                values.add(abs(v))
                if v < 0:
                    negatives.add(-v)
                if pct:
                    percents.add(abs(v))
                if 0 < abs(v) <= 1 and places:  # a share written as a fraction
                    percents.add(round(abs(v) * 100, 10))
                if places:
                    decimals.add((round(abs(v), places), places))
        self.values, self.negatives, self.percents = sorted(values), sorted(negatives), sorted(percents)
        self.decimals = decimals

    @staticmethod
    def _near(values: list[float], value: float, tol: float) -> bool:
        i = bisect.bisect_left(values, value - tol - 1e-9)
        return i < len(values) and values[i] <= value + tol + 1e-9

    def has(self, value: float, tol: float, need: int | None = None, percent: bool = False) -> bool:
        if need is not None and (round(abs(value), need), need) not in self.decimals:
            return False
        pool = self.negatives if value < 0 else (self.percents if percent else self.values)
        return self._near(pool, abs(value), tol)


def _source_numbers(text: str) -> list[tuple[float, int, bool]]:
    """(value, decimals written, is a percent) for every number of a source text. A tool result ('result_id: ...') is
    read line by line: the '#' lines as prose, the table cell by cell, so that a CSV row is never read as one grouped
    number and a grouped number in a cell is never split into its groups."""
    if not text.startswith("result_id:"):
        return _prose_numbers(text, False)
    out: list[tuple[float, int, bool]] = []
    table = []
    for line in text.splitlines():
        if line.startswith(("#", "result_id:")):
            out += _prose_numbers(line, False)
        else:
            table.append(line)
    rows = list(csv.reader(table))
    header = rows[0] if rows else []
    for cell in header:
        out += _prose_numbers(cell, False)
    for row in rows[1:]:
        for i, cell in enumerate(row):
            col = header[i] if i < len(header) else ""
            out += _prose_numbers(cell, col.endswith("pct") or "percent" in col.lower())
    return out


def _prose_numbers(text: str, percent: bool) -> list[tuple[float, int, bool]]:
    out = []
    for m in _matches(text):
        pct = percent or bool(PERCENT.match(m.string[m.end():]))
        sign = -1.0 if _negative(m) else 1.0
        scale = SCALES.get(m["scale"] or "", 1.0)
        digits = re.sub(r"[,\s  ]", "", m["int"])
        if m["sep"] and m["dec"]:
            if m["sep"] == "," and len(m["dec"]) == 3 and re.fullmatch(r"[1-9]\d{0,2}", m["int"]):
                out.append((sign * float(m["int"] + m["dec"]) * scale, 0, pct))  # "12,000" in a source: thousands
            else:
                out.append((sign * float(f"{digits}.{m['dec']}") * scale, len(m["dec"]), pct))
        else:
            out.append((sign * float(digits) * scale, 0, pct))
    return out


def check(answer: str, sources: list[str], question: str = "") -> dict:
    """{checked: numbers looked for, skipped: numbers not checked (years, small whole numbers, units), unverified: those
    found nowhere, from_question: those found only in the question (both as written), ok: none of either}."""
    src, asked = Sources(sources), Sources([question])
    out = empty()
    for m in _matches(answer):
        if _skipped(m):
            out["skipped"] += 1
            continue
        out["checked"] += 1
        cands, pct = _candidates(m), _whole_percent(m)
        if any(src.has(v, tol, need, pct) for v, tol, need in cands):
            continue
        bucket = out["from_question"] if any(asked.has(v, tol, need) for v, tol, need in cands) else out["unverified"]
        written = _written(m)
        if written not in bucket:
            bucket.append(written)
    out["ok"] = not out["unverified"] and not out["from_question"]
    return out
