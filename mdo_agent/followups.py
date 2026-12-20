"""Suggested follow-up questions, built by the server from the tool calls of an answer. No model call.

After an answer, the web app offers two or three questions the tools can answer next, built from the tools the answer
called, their arguments and a label of their result tables (the top place of a ranking, the last year of a trend, the
disease with the most cases in a year): after a national trend, the same by region; after a ranking, the trend in the
first place; after a comparison of two years, the same by region; after a document search, a data question on the
disease it names.

They only ask what the tools give: notified cases, incidence, weekly curves, the usual season, rankings, comparisons
cut to the same week, and reporting. Never a cause, a forecast, a recommendation, or a death count of a district and a
week (masked from 1 to 4): no suggestion asks for deaths below the region. None after an error or a refusal.

The language follows the question's (French or English), from a short list of French words.
"""
from __future__ import annotations

import re

from .catalog import DISEASES, FIRST_STABLE_DISTRICT_YEAR, BadInput, norm, resolve_disease

MAX = 3
# Words that mark a French question. Accented letters count too.
FRENCH = re.compile(r"\b(?:le|la|les|des|du|de|une?|est|sont|quels?|quelles?|combien|comment|dans|pour|par|sur|avec|entre|"
                    r"cas|ann[ée]es?|semaines?|r[ée]gions?|districts? sanitaires?|d[ée]c[èe]s|depuis|plus|moins|et|ou|qui|que|quoi)\b",
                    re.IGNORECASE)
ENGLISH = re.compile(r"\b(?:the|of|in|which|what|how|did|does|is|are|cases|year|years|week|weeks|region|regions|deaths|since|and|or|"
                     r"compare|show|highest|lowest)\b", re.IGNORECASE)
DATA_TOOLS = {"list_diseases", "list_years", "list_places", "get_year_overview", "get_disease_trend", "get_weekly_curve", "rank_places",
              "compare_years", "get_seasonality", "get_malaria_testing", "get_meningitis_alerts", "get_reporting", "get_maternal_deaths",
              "compare_dhis2_2024", "get_validation_checks", "search_data_notes", "list_model_results", "get_model_result"}
DOC_TOOLS = {"search_documents", "list_documents"}


def language(text: str) -> str:
    """fr or en: the language with more of its common words in the text; accented letters count for French."""
    fr = len(FRENCH.findall(text)) + len(re.findall(r"[éèêàùçôîû]", text, re.IGNORECASE))
    return "fr" if fr > len(ENGLISH.findall(text)) else "en"


def _disease(name: object) -> str | None:
    try:
        return resolve_disease(str(name or ""))
    except BadInput:
        return None


def _lower_first(s: str) -> str:
    """measles, malaria (confirmed), PFA: lower the first letter unless the word is an acronym."""
    return s[:1].lower() + s[1:] if len(s) > 1 and not s[1].isupper() else s


def _name(dz: str, lang: str) -> str:
    return _lower_first(dz if lang == "fr" else DISEASES[dz]["en"])


def _de(word: str) -> str:
    """French "de" with its elision: de rougeole, d'hépatite."""
    return ("d'" if norm(word)[:1] in "aeiouhy" else "de ") + word


def _rows(results: dict, call: dict) -> list[dict]:
    r = (results or {}).get(call.get("result_id") or "")
    if not r:
        return []
    rows = r.get("rows")
    return rows.to_dict("records") if hasattr(rows, "to_dict") else list(rows or [])


def _int(v: object) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _last_year(rows: list[dict], args: dict) -> int | None:
    years = [y for y in (_int(r.get("year")) for r in rows) if y]
    if years:
        return max(years)
    found = re.findall(r"(?:19|20)\d{2}", str(args.get("years") or args.get("year") or ""))
    return max(map(int, found)) if found else None


def _one_place(args: dict) -> str:
    """The place of a call when it names exactly one."""
    parts = [p.strip() for p in str(args.get("places") or args.get("region") or "").split(",") if p.strip()]
    return parts[0] if len(parts) == 1 else ""


class _Say:
    """The sentences of the suggestions, in one language."""

    def __init__(self, lang: str):
        self.fr = lang == "fr"
        self.lang = lang

    def trend_by_region(self, d: str, years: str) -> str:
        if self.fr:
            return f"Comment les cas notifiés {_de(d)} ont-ils évolué par région{' en ' + years if years else ''} ?"
        return f"How did notified {d} cases change by region{', ' + years if years else ''}?"

    def trend_in(self, d: str, place: str) -> str:
        if self.fr:
            return f"Comment les cas notifiés {_de(d)} ont-ils évolué année par année à {place} ?"
        return f"How did notified {d} cases change year by year in {place}?"

    def trend(self, d: str) -> str:
        if self.fr:
            return f"Comment les cas notifiés {_de(d)} ont-ils évolué année par année au niveau national ?"
        return f"How did notified {d} cases change year by year nationally?"

    def rank(self, d: str, year: int, level: str) -> str:
        if self.fr:
            where = "Quelles régions" if level == "region" else "Quels districts sanitaires"
            return f"{where} avaient l'incidence {_de(d)} la plus élevée en {year} ?"
        where = "regions" if level == "region" else "health districts"
        return f"Which {where} had the highest {d} incidence in {year}?"

    def weekly(self, d: str, year: int, place: str = "") -> str:
        if self.fr:
            return f"Montre la courbe hebdomadaire des cas {_de(d)}{' à ' + place if place else ''} en {year}."
        return f"Show the weekly curve of {d} cases{' in ' + place if place else ''} in {year}."

    def weekly_two(self, d: str, a: int, b: int) -> str:
        if self.fr:
            return f"Montre les courbes hebdomadaires des cas {_de(d)} en {a} et {b}."
        return f"Show the weekly curves of {d} cases in {a} and {b}."

    def season(self, d: str, place: str = "") -> str:
        if self.fr:
            return f"Quelle est la saison habituelle {_de(d)}{' à ' + place if place else ''}, et sa semaine de pic ?"
        return f"What is the usual season of {d}{' in ' + place if place else ''}, and its peak week?"

    def compare_by(self, d: str, a: int, b: int, level: str) -> str:
        if self.fr:
            by = "région" if level == "region" else "district sanitaire"
            return f"Compare les cas {_de(d)} en {a} et {b} par {by}, jusqu'à la même semaine."
        by = "region" if level == "region" else "health district"
        return f"Compare {d} cases in {a} and {b} by {by}, up to the same week."

    def reporting(self, year: int | None, by_region: bool) -> str:
        if self.fr:
            return f"Quelle était la complétude du rapportage{' par région' if by_region else ''}{' en ' + str(year) if year else ''} ?"
        return f"How complete was reporting{' by region' if by_region else ''}{' in ' + str(year) if year else ''}?"

    def maternal_by_region(self) -> str:
        if self.fr:
            return "Combien de décès maternels ont été notifiés et investigués par région et par année ?"
        return "How many maternal deaths were notified and investigated by region and year?"

    def testing_by_region(self) -> str:
        if self.fr:
            return "Quelle était la positivité des tests de paludisme par région ?"
        return "What was malaria test positivity by region?"

    def coverage(self) -> str:
        if self.fr:
            return "Quelles séries de maladies les données couvrent-elles, et pour quelles années ?"
        return "Which disease series do the data cover, and for which years?"


def _from_call(call: dict, rows: list[dict], say: _Say) -> list[str]:
    tool, args = call.get("tool"), call.get("args") or {}
    dz = _disease(args.get("disease"))
    d = _name(dz, say.lang) if dz else ""
    level = norm(args.get("level") or ("region" if tool == "rank_places" else "national"))
    last = _last_year(rows, args)
    place = _one_place(args)
    out: list[str] = []
    if tool == "get_disease_trend" and d:
        if level == "national":
            out.append(say.trend_by_region(d, str(args.get("years") or "")))
            if last:
                out.append(say.rank(d, last, "region"))
        elif place:
            if last:
                out.append(say.weekly(d, last, place))
            if level == "region":
                out.append(say.season(d, place))
        elif last and last >= FIRST_STABLE_DISTRICT_YEAR and level == "region":
            out.append(say.rank(d, last, "district"))
    elif tool == "rank_places" and d:
        year = _int(args.get("year"))
        top = next((r.get("place") for r in rows if _int(r.get("rank")) == 1 and r.get("place")), None)
        if top:
            out.append(say.trend_in(d, str(top)))
        if year and level == "region" and year >= FIRST_STABLE_DISTRICT_YEAR:
            out.append(say.rank(d, year, "district"))
        elif year and top:
            out.append(say.weekly(d, year, str(top)))
    elif tool == "compare_years" and d:
        a, b = _int(args.get("year_a")), _int(args.get("year_b"))
        if a and b:
            if level == "national":
                out.append(say.compare_by(d, a, b, "region"))
            elif level == "region" and min(a, b) >= FIRST_STABLE_DISTRICT_YEAR:
                out.append(say.compare_by(d, a, b, "district"))
            out.append(say.weekly_two(d, a, b))
    elif tool == "get_weekly_curve" and d:
        out.append(say.season(d, place if level == "region" else ""))
        if level == "national" and last:
            out.append(say.rank(d, last, "region"))
        if last:
            out.append(say.reporting(last, level == "national"))
    elif tool == "get_seasonality" and d:
        out.append(say.trend_in(d, place) if place else say.trend(d))
    elif tool == "get_year_overview":
        year = _int(args.get("year"))
        top = _disease(rows[0].get("disease")) if rows else None
        if top:
            name = _name(top, say.lang)
            out.append(say.trend(name))
            if year:
                out.append(say.rank(name, year, "region"))
    elif tool == "get_meningitis_alerts":
        name = _name("Méningite", say.lang)
        if last:
            out += [say.rank(name, last, "region"), say.weekly(name, last)]
    elif tool == "get_reporting" and level == "national":
        out.append(say.reporting(last, True))
    elif tool == "get_maternal_deaths" and level == "national":
        out.append(say.maternal_by_region())
    elif tool == "get_malaria_testing" and level == "national":
        out.append(say.testing_by_region())
    return out


def _from_documents(calls: list[dict], say: _Say) -> list[str]:
    """After a document search alone: a data question on the disease the search names, or what the data cover."""
    words = " ".join(str((c.get("args") or {}).get(k) or "") for c in calls for k in ("query", "topic"))
    key = f" {norm(words)} "
    for dz, info in DISEASES.items():
        names = {norm(dz), norm(info["en"]), *map(norm, info["aliases"])}
        if any(n and f" {n} " in key for n in names):
            name = _name(dz, say.lang)
            return [say.trend(name), say.season(name)]
    return [say.coverage()]


def build(question: str, tool_calls: list[dict], results: dict | None = None) -> list[str]:
    """Two or three follow-up questions, in the language of the question, from the answer's tool calls (each
    {tool, args, result_id}) and the result tables (results[result_id]["rows"]). Empty when there is nothing to build on."""
    say = _Say(language(question))
    data = [c for c in tool_calls or [] if c.get("tool") in DATA_TOOLS]
    docs = [c for c in tool_calls or [] if c.get("tool") in DOC_TOOLS]
    found: list[str] = []
    for call in data:
        found += _from_call(call, _rows(results, call), say)
    if not data and docs:
        found += _from_documents(docs, say)
    asked = norm(question)
    out: list[str] = []
    for q in found:
        if norm(q) != asked and q not in out:
            out.append(q)
    return out[:MAX]
