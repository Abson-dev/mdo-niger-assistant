"""A fixed example of an answer, written by the server from the tables: no model, no API key, no cost.

It shows a new user what an answer looks like (the text, the weekly chart, the cautions, the check of the figures, the
provenance and the tool calls) before anyone spends anything. Its figures are read with the assistant's own tools, so
it follows the data after each rebuild, and death totals that include masked district-weeks come out as ranges, as
in any answer.
"""
from __future__ import annotations

import pandas as pd

from . import grounding, tools
from .catalog import DISEASES

DISEASE = "Méningite"
EARLIER_YEARS = 3


def _pick_disease(last_year: int) -> str:
    """Meningitis, or the disease with the most cases in the last year (the invented demo data may lack it)."""
    a = tools._table("annual.csv")
    a = a[(a.level == "national") & (a.year == last_year) & a.cases.gt(0)]
    if DISEASE in set(a.disease):
        return DISEASE
    return str(a.sort_values("cases", ascending=False).disease.iloc[0])


def _deaths(row: pd.Series) -> str:
    """Deaths as the tools give them: exact, or a range where the total includes masked district-weeks."""
    if pd.notna(row.get("deaths")):
        return f"{row['deaths']:,.0f} deaths"
    if pd.isna(row.get("deaths_low")):
        return "deaths not reported"
    return (f"between {row['deaths_low']:,.0f} and {row['deaths_high']:,.0f} deaths (the total includes "
            f"{row['deaths_masked_cells']:,.0f} district-weeks whose deaths are masked)")


def _rows(rid: str) -> pd.DataFrame:
    return tools.RESULTS[rid]["rows"]


def build() -> dict:
    """The example as the web app shows an answer: question, text, published chart, cautions, check, provenance and
    tool calls."""
    tools.begin_question()
    last_weeks = tools._last_weeks()
    last = max(last_weeks)
    week = last_weeks[last]
    earlier = [y for y in sorted(last_weeks) if y < last][-EARLIER_YEARS:]
    disease = _pick_disease(last)
    label = DISEASES.get(disease, {}).get("en", disease)
    years = f"{earlier[0]}-{last}" if earlier else str(last)
    question = f"How do {label.lower()} cases in {last} compare with the previous years, up to the same week?"

    tools.get_weekly_curve.call({"disease": disease, "years": years})
    curve = list(tools.RESULTS)[-1]
    cut = week if week < 52 else 0
    tools.get_disease_trend.call({"disease": disease, "years": years, "through_week": cut})
    trend = _rows(list(tools.RESULTS)[-1]).set_index("year")
    change = None
    if earlier:
        tools.compare_years.call({"disease": disease, "year_a": earlier[-1], "year_b": last})
        change = _rows(list(tools.RESULTS)[-1]).iloc[0].get("cases_change_pct")

    span = f"weeks 1 to {week} of each year" if cut else "full years"
    lines = ["A fixed example: the server wrote this answer from the tables, with no model and at no cost. "
             "Ask your own question below.", "", f"**{label}, national, {span}.**", ""]
    for y in sorted(trend.index, reverse=True):
        r = trend.loc[y]
        when = f"(the last year in the data, to week {week})" if y == last and cut else "(same weeks)" if cut else ""
        lines.append(f"- **{y}** {when}: {r['cases']:,.0f} cases, {r['incidence_per_100k']:.2f} per 100,000; {_deaths(r)}.".replace("  ", " "))
    if change is not None and pd.notna(change):
        lines.append(f"- Cases in {last} against {earlier[-1]}, over the same weeks: {change:+.1f}%.")
    weekly = _rows(curve)
    this_year = weekly[(weekly.year == last) & weekly.cases.notna()]
    if len(this_year):
        top = this_year.sort_values(["cases", "week"], ascending=[False, True]).iloc[0]
        lines.append(f"- The highest week of {last} so far is week {int(top['week'])}, with {top['cases']:,.0f} cases.")
    lines += ["", "These are notified cases, not true incidence: they depend on who consults and on reporting. Every year is "
              f"cut to the same week so that {last} is compared like for like. Deaths from 1 to {tools.BELOW - 1} in a district "
              "and a week are masked under a provisional small-count rule, so a death total that includes them is given as a "
              "range, never as an exact value. The tables describe these changes; they do not explain them."]
    text = "\n".join(lines)

    tools.publish_result.call({"result_id": curve, "chart": "line", "x": "week", "y": "cases", "series": "year",
                               "title": f"{label}: weekly cases, {years.replace('-', ' to ')}",
                               "note": f"National. {last} stops at week {week}." if cut else "National."})
    outputs = list(tools.OUTPUTS)
    provenance = {**tools.answer_provenance(), "model": "none (fixed example)"}
    return {"example": True, "question": question, "text": text, "published": tools.PUBLISHED[0] if tools.PUBLISHED else None,
            "tool_calls": list(tools.TRACE), "caveats": list(tools.CAVEATS), "grounding": grounding.check(text, outputs, question),
            "provenance": provenance}
