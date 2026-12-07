"""Check that every figure in an answer comes from the tool results of the question.

Adapted from wfp_agent/grounding.py of wfp-chad-data-assistant, which follows IFPRI's RIAPA-AI (Discussion Paper 2424,
2026): the model's narrative must rest only on numbers the deterministic tools produced. After the model has written
its answer, this module extracts every number the answer states and looks for it, at the precision the answer gives,
among the numbers of this question's tool outputs. Nothing else is a source:
- not the question: a number found only there is reported apart, "from the question, not checked", because a user
  can write any figure and the model must not pass it on as a result;
- not the earlier turns: the browser sends them back with each question, so they can say anything;
- not the instructions or the tool descriptions, which the model could quote as if they were results;
- not the reference documents: a number found only in the passages that search_documents returned is reported apart,
  "from the documents", attributed to them and not checked against the tables. It is not a verified figure of the data.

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
  fall of 3.2 points" is a normal way to write -3.2.

Units. A source value has a unit when the repository knows it: a cell of a column named as a count (cases, deaths and
their _low/_high bounds, population, tests, reports...) or as a percentage (*_pct), a '#' line's "name=value", or a
number written with % or a count noun. A figure written with % (or "percent", "pour cent", "points", "pp") that is
found only as a count, or a figure written with a count noun that is found only as a percentage, is reported as a unit
mismatch. Where the unit of the source value is unknown (a rate per 100,000, a model table, a year), the figure counts
as found and its unit as not checked.

Direction. In one sentence, an explicit change between two figures ("from X to Y", "de X à Y", "passé de X à Y",
"X → Y") together with a word of direction (rose, increased, up, grew, hausse, augmenté, progressé / fell, decreased,
dropped, down, declined, baisse, diminué, reculé) is checked: if the word contradicts the order of the two figures, or
the figures are equal, the sentence is reported as a direction mismatch. The check is conservative and leaves out, as
not checked: a sentence with no direction word or with words of both directions, a negation, two changes or a chain
("from X to Y to Z"), a range or a masked death total ("between", "fewer than", a pair of _low and _high bounds of a
tool result), years and weeks, and a pair whose figures are not both found in the tool results. Claims "by N points"
and relative claims ("twice as high") are not checked.

Not checked, and counted as such: whole numbers from 0 to 12 (counts, ranks, months) unless directly followed by % or a
count noun (deaths, cases, households, people, children, women, in French or English); years (4 digits without
separator, 1990 to 2035, not followed by a count noun or %); the unit of a rate ("per 100,000"); the page of a citation
("p. 45", "pp. 12-14", "page 7"); dates; and numbers that are part of a name (R1, t03, hhh4), which are not read as
numbers at all.

A direction or unit mismatch is first sent back to the model, once, to correct the sentence or remove the claim
(mdo_agent/agent.py); what remains is reported to the reader, with the numbers not found. They are warnings, not
proofs: a number can be found by chance, and the check cannot tell whether a found number is used in the right place.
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
# A figure written as a share: with %, or as percentage points (for the unit check only).
SHARE = re.compile(r"\s*(?:%|pour\s?cent\b|per\s?cent\b|points?\b|pts?\b|pp\b)", re.IGNORECASE)
PER = re.compile(r"(?:\bper|\bpour|/)\s*$", re.IGNORECASE)
# The page of a citation: "p. 45", "pp. 12-14", "page 7".
PAGE = re.compile(r"(?:\bpp?\.|\bpages?)\s*(?:\d+\s*[-,]\s*)?$", re.IGNORECASE)
UNITS = {1e3, 1e4, 1e5, 1e6}
# (value, tolerance, decimals a source must write it with, or None)
Candidate = tuple[float, float, "int | None"]

# Source columns whose values are counts. A column ending in pct (cfr_pct, completeness_pct...) holds percentages. The
# bounds of a range (_low, _high) and a year suffix (cases_2023) take the unit of their column.
COUNT_COLUMNS = {"cases", "deaths", "deaths_notified", "deaths_investigated", "total_cases", "total_deaths", "peak_cases", "tested", "positive",
                 "population", "reports_expected", "reports_not_received", "workbook_cases", "dhis2_cases", "items", "alert_weeks",
                 "epidemic_weeks", "district_weeks", "mean_cases", "lowest", "highest", "districts", "obs", "Cases"}
UNIT_KINDS = ("count", "percent", "other")

# Words of direction, in English and French. "up to" is a bound and "broken down" a split, not a change.
UP = re.compile(r"\b(?:ris(?:e|es|en|ing)|rose|increas(?:e|ed|es|ing)|grew|grow(?:s|n|ing)?|climb(?:s|ed|ing)?|up(?!\s+to\b)|"
                r"hausses?|augment\w*|progress[ée]\w*|progression|accru\w*|accroissement|mont[ée]\w*)\b", re.IGNORECASE)
DOWN = re.compile(r"\b(?:fall(?:s|en|ing)?|fell|decreas(?:e|ed|es|ing)|drop(?:s|ped|ping)?|(?<!broken )(?<!break )down|declin(?:e|ed|es|ing)|"
                  r"baiss\w*|diminu\w*|recul\w*|chut\w*|r[ée]duit\w*|r[ée]duction|d[ée]clin\w*)\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|instead|rather|pas|ni|jamais|sans|plut[ôo]t)\b|n['’]t\b", re.IGNORECASE)
# A range, or a total that includes masked weeks: its two figures are bounds, not the ends of a change.
RANGE_WORDS = re.compile(r"mask|masqu|fewer than|less than|moins de|range|fourchette|between|entre|at least|at most|au moins|au plus|"
                         r"includes|inclu|small-count|petits effectifs", re.IGNORECASE)
FROM = re.compile(r"(?:\bfrom|\bde|\bd['’])\s*$", re.IGNORECASE)
TO = re.compile(r"(?:\bto|\bà)\s+$", re.IGNORECASE)
ARROW = re.compile(r"^[^\d.;:!?]{0,20}?(?:→|->|=>|⟶)\s*$")
# "une baisse de 10 à 15 %": after a noun of direction, "de X à Y" can be the size of the change, not its ends.
SIZE_OF = re.compile(r"\b(?:hausse|baisse|augmentation|diminution|recul|progression|chute|r[ée]duction)s?\s+(?:de|d['’])\s*$", re.IGNORECASE)
WEEK = re.compile(r"(?:\bweeks?|\bsemaines?|\bsem\.?|\bS|\bW)\s*$", re.IGNORECASE)
CHAIN = re.compile(r"^\s*(?:to|à|→|->|-|\u2013)\s*[-−]?\d", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def empty() -> dict:
    return {"checked": 0, "skipped": 0, "unverified": [], "from_question": [], "from_documents": [], "unit_mismatch": [], "unit_not_checked": 0,
            "direction_mismatch": [], "directions_checked": 0, "directions_not_checked": 0, "ok": True}


def column_unit(col: str) -> str:
    """count, percent or other (unknown), from a column name."""
    base = re.sub(r"_(?:19|20)\d{2}$", "", str(col).strip())
    base = re.sub(r"_(?:low|high)$", "", base)
    if base.lower().endswith("pct") or "percent" in base.lower():
        return "percent"
    if base in COUNT_COLUMNS or base.endswith("_masked_cells"):
        return "count"
    return "other"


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
    if _is_year(m) or (whole and not m["scale"] and PAGE.search(m.string[:m.start("int")])):
        return True
    return whole and not m["scale"] and abs(value) <= 12 and not counted


def _is_year(m: re.Match) -> bool:
    """A year: 4 digits from 1990 to 2035, without separator, sign or scale, not followed by a count noun or %."""
    after = m.string[m.end():]
    if COUNT.match(after) or PERCENT.match(after):
        return False
    return bool(re.fullmatch(r"\d{4}", m["int"])) and not (m["sep"] or m["scale"] or _negative(m)) and 1990 <= int(m["int"]) <= 2035


def _written_unit(m: re.Match) -> str | None:
    """percent or count when the answer writes the figure with one, else None."""
    after = m.string[m.end():]
    if SHARE.match(after):
        return "percent"
    if COUNT.match(after):
        return "count"
    return None


def _whole_percent(m: re.Match) -> bool:
    return bool(PERCENT.match(m.string[m.end():])) and not m["sep"] and not m["scale"]


class Sources:
    """The numbers an answer may state, sorted for fast lookup by unit (count, percent, other): all values, negative
    values, percent values, the values written with a given number of decimals, and the (low, high) pairs of the
    ranges that tool results give for totals that include masked weeks."""

    def __init__(self, texts: list[str]):
        values: dict[str, set] = {u: set() for u in UNIT_KINDS}
        negatives: dict[str, set] = {u: set() for u in UNIT_KINDS}
        percents, decimals, ranges = set(), set(), set()
        for text in texts:
            nums, pairs = _source_numbers(text or "")
            ranges |= pairs
            for v, places, unit in nums:
                values[unit].add(abs(v))
                if v < 0:
                    negatives[unit].add(-v)
                if unit == "percent":
                    percents.add(abs(v))
                if 0 < abs(v) <= 1 and places and unit != "count":  # a share written as a fraction
                    percents.add(round(abs(v) * 100, 10))
                if places:
                    decimals.add((round(abs(v), places), places))
        self.by_unit = {u: sorted(values[u]) for u in UNIT_KINDS}
        self.negatives_by_unit = {u: sorted(negatives[u]) for u in UNIT_KINDS}
        self.values = sorted(set().union(*values.values()))
        self.negatives = sorted(set().union(*negatives.values()))
        self.percents = sorted(percents)
        self.decimals = decimals
        self.ranges = ranges

    @staticmethod
    def _near(values: list[float], value: float, tol: float) -> bool:
        i = bisect.bisect_left(values, value - tol - 1e-9)
        return i < len(values) and values[i] <= value + tol + 1e-9

    def has(self, value: float, tol: float, need: int | None = None, percent: bool = False) -> bool:
        if need is not None and (round(abs(value), need), need) not in self.decimals:
            return False
        pool = self.negatives if value < 0 else (self.percents if percent else self.values)
        return self._near(pool, abs(value), tol)

    def units(self, value: float, tol: float, need: int | None = None, whole_percent: bool = False, share: bool = False) -> set[str]:
        """The units of the source values a written number matches: empty when it is found nowhere. A whole-number
        percentage matches percent values only; a figure written as a share may also match a fraction times 100."""
        if need is not None and (round(abs(value), need), need) not in self.decimals:
            return set()
        if whole_percent and value >= 0:
            return {"percent"} if self._near(self.percents, value, tol) else set()
        pools = self.negatives_by_unit if value < 0 else self.by_unit
        out = {u for u in UNIT_KINDS if self._near(pools[u], abs(value), tol)}
        if share and value >= 0 and self._near(self.percents, value, tol):
            out.add("percent")
        return out

    def is_range(self, low: float, high: float, tol_low: float, tol_high: float) -> bool:
        """Whether a tool result gives (low, high) as the two bounds of one range."""
        return any(abs(a - low) <= tol_low + 1e-9 and abs(b - high) <= tol_high + 1e-9 for a, b in self.ranges)


def _source_numbers(text: str) -> tuple[list[tuple[float, int, str]], set[tuple[float, float]]]:
    """(value, decimals written, unit) for every number of a source text, and the (low, high) pairs of its ranges. A tool
    result ('result_id: ...') is read line by line: the '#' lines as prose, the table cell by cell, so that a CSV row is
    never read as one grouped number and a grouped number in a cell is never split into its groups."""
    pairs = {(float(a.replace(",", "")), float(b.replace(",", "")))
             for a, b in re.findall(r"(-?[\d,]+(?:\.\d+)?) to (-?[\d,]+(?:\.\d+)?) \(includes masked weeks\)", text)}
    if not text.startswith("result_id:"):
        return _prose_numbers(text, "other"), pairs
    out: list[tuple[float, int, str]] = []
    table = []
    for line in text.splitlines():
        if line.startswith(("#", "result_id:")):
            out += _prose_numbers(line, "other")
        else:
            table.append(line)
    rows = list(csv.reader(table))
    header = rows[0] if rows else []
    for cell in header:
        out += _prose_numbers(cell, "other")
    units = [column_unit(c) for c in header]
    # Columns <base>_low and <base>_high (with an optional year suffix) are the bounds of one range in each row.
    bounds = [(i, header.index(c.replace("_low", "_high", 1))) for i, c in enumerate(header)
              if re.search(r"_low(?:_\d{4})?$", c) and c.replace("_low", "_high", 1) in header]
    for row in rows[1:]:
        for i, cell in enumerate(row):
            out += _prose_numbers(cell, units[i] if i < len(units) else "other")
        for i, j in bounds:
            try:
                pairs.add((float(row[i]), float(row[j])))
            except (ValueError, IndexError):
                continue
    return out, pairs


def _prose_numbers(text: str, unit: str) -> list[tuple[float, int, str]]:
    """The numbers of a text, each with its unit: the unit given (a column's), else % or a count noun after the number,
    else the column named just before it ("deaths=41")."""
    out = []
    for m in _matches(text):
        after, before = m.string[m.end():], m.string[:m.start()]
        u = unit
        if u == "other":
            named = re.search(r"(\w+)=\s*$", before)
            u = "percent" if PERCENT.match(after) else "count" if COUNT.match(after) else column_unit(named[1]) if named else "other"
        sign = -1.0 if _negative(m) else 1.0
        scale = SCALES.get(m["scale"] or "", 1.0)
        digits = re.sub(r"[,\s  ]", "", m["int"])
        if m["sep"] and m["dec"]:
            if m["sep"] == "," and len(m["dec"]) == 3 and re.fullmatch(r"[1-9]\d{0,2}", m["int"]):
                out.append((sign * float(m["int"] + m["dec"]) * scale, 0, u))  # "12,000" in a source: thousands
            else:
                out.append((sign * float(f"{digits}.{m['dec']}") * scale, len(m["dec"]), u))
        else:
            out.append((sign * float(digits) * scale, 0, u))
    return out


def _direction(sentence: str) -> str | None:
    """rise or fall when the sentence has words of one direction only."""
    up, down = bool(UP.search(sentence)), bool(DOWN.search(sentence))
    return "rise" if up and not down else "fall" if down and not up else None


def _changes(sentence: str) -> list[tuple[re.Match, re.Match, bool]]:
    """The explicit changes between two figures of a sentence: (from, to, checkable). Years and weeks are not figures."""
    figures = [m for m in _matches(sentence) if not _is_year(m) and not WEEK.search(m.string[:m.start()])]
    out = []
    for a, b in zip(figures, figures[1:], strict=False):
        gap, before = a.string[a.end():b.start()], a.string[:a.start()]
        arrow = bool(ARROW.match(gap))
        if not arrow and not (FROM.search(before) and TO.search(gap) and len(gap) <= 60):
            continue
        checkable = not CHAIN.match(a.string[b.end():])
        if not arrow and SIZE_OF.search(before) and "percent" in (_written_unit(a), _written_unit(b)):
            checkable = False
        out.append((a, b, checkable))
    return out


def _check_directions(answer: str, src: Sources, out: dict) -> None:
    for sentence in SENTENCE.split(answer or ""):
        changes = _changes(sentence)
        if not changes:
            continue
        word = _direction(sentence)
        if len(changes) != 1 or not changes[0][2] or word is None or NEGATION.search(sentence) or RANGE_WORDS.search(sentence):
            out["directions_not_checked"] += len(changes)
            continue
        a, b, _ = changes[0]
        # Only the readings of each figure that the tool results hold ("3,129" is not 3.129 unless a source says so).
        ca, cb = ([c for c in _candidates(m) if src.has(*c)] for m in (a, b))
        if not (ca and cb) or any(src.is_range(x, y, tx, ty) for x, tx, _ in ca for y, ty, _ in cb):
            out["directions_not_checked"] += 1
            continue
        out["directions_checked"] += 1
        # Reported only when every reading of the two figures contradicts the word (or the figures are equal).
        if not any((y > x) if word == "rise" else (y < x) for x, _, _ in ca for y, _, _ in cb):
            out["direction_mismatch"].append({"sentence": sentence.strip()[:300], "from": _written(a), "to": _written(b), "says": word})


def problems(g: dict) -> list[str]:
    """The mismatches of a check, as sentences for the model to correct: direction and unit only. Figures not found are
    shown to the reader, not sent back."""
    out = [f"\"{d['sentence']}\" says it {'rose' if d['says'] == 'rise' else 'fell'}, but the figures go from {d['from']} "
           f"to {d['to']}." for d in g.get("direction_mismatch") or []]
    out += [f"{w} is in the tool results only as a value of another unit (a count written as a percentage or points, "
            "or a percentage written as a count)." for w in g.get("unit_mismatch") or []]
    return out


def check(answer: str, sources: list[str], question: str = "", documents: list[str] | None = None) -> dict:
    """{checked: numbers looked for, skipped: numbers not checked (years, small whole numbers, units, pages), unverified:
    those found nowhere, from_documents: those found only in the reference documents' passages (documents), not in the
    data's tool results, from_question: those found only in the question (all as written), unit_mismatch: those found only as
    a value of another unit, unit_not_checked: found, written with a unit, but only as values of unknown unit,
    direction_mismatch: sentences whose word of direction contradicts their two figures ({sentence, from, to, says}),
    directions_checked and directions_not_checked: the changes "from X to Y" checked or left out, ok: no warning}."""
    src, asked, docs = Sources(sources), Sources([question]), Sources(documents or [])
    out = empty()
    for m in _matches(answer):
        if _skipped(m):
            out["skipped"] += 1
            continue
        out["checked"] += 1
        cands, pct, unit = _candidates(m), _whole_percent(m), _written_unit(m)
        found = set().union(*(src.units(v, tol, need, pct, unit == "percent") for v, tol, need in cands))
        written = _written(m)
        if found:
            if unit is None or unit in found:
                continue
            if found == {"percent" if unit == "count" else "count"}:
                if written not in out["unit_mismatch"]:
                    out["unit_mismatch"].append(written)
            else:
                out["unit_not_checked"] += 1
            continue
        if any(docs.has(v, tol, need, pct) for v, tol, need in cands):
            bucket = out["from_documents"]
        elif any(asked.has(v, tol, need) for v, tol, need in cands):
            bucket = out["from_question"]
        else:
            bucket = out["unverified"]
        if written not in bucket:
            bucket.append(written)
    _check_directions(answer, src, out)
    out["ok"] = not (out["unverified"] or out["from_question"] or out["unit_mismatch"] or out["direction_mismatch"])
    return out
