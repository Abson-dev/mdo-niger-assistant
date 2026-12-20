"""Follow-up questions built by the server from an answer's tool calls (mdo_agent/followups.py): what they suggest,
in which language, and what they never ask."""
import re

from mdo_agent import followups, tools

# What a suggestion must never ask: a cause, a forecast, a recommendation, or deaths below the region (masked).
FORBIDDEN = re.compile(r"\b(?:why|cause[sd]?|because|forecast|predict\w*|recommend\w*|should|pourquoi|caus\w*|pr[ée]vo\w*|pr[ée]vi\w*|"
                       r"recommand\w*|faudrait|faut)\b", re.IGNORECASE)


def run(tool, **kw):
    """One tool call, as the agent makes it: its trace entry and the result tables."""
    tools.begin_question()
    tool.call(kw)
    return list(tools.TRACE), tools.RESULTS


def safe(questions):
    for q in questions:
        assert not FORBIDDEN.search(q), q
        assert not re.search(r"district", q, re.IGNORECASE) or not re.search(r"deaths|décès", q, re.IGNORECASE), q
    return questions


def test_language_follows_the_question():
    assert followups.language("Quels districts ont dépassé le seuil épidémique de méningite en 2024 ?") == "fr"
    assert followups.language("How does confirmed malaria in 2024 compare with 2023, up to the same week?") == "en"
    assert followups.language("Which regions had the most Méningite cases in 2022?") == "en"


def test_after_a_national_trend_the_same_by_region_and_a_ranking():
    calls, results = run(tools.get_disease_trend, disease="Rougeole", years="2019-2022")
    got = safe(followups.build("How did measles change since 2019?", calls, results))
    assert got[0] == "How did notified measles cases change by region, 2019-2022?"
    assert got[1] == "Which regions had the highest measles incidence in 2022?"


def test_after_a_regional_ranking_the_trend_in_the_top_region():
    calls, results = run(tools.rank_places, disease="Méningite", year=2022)
    top = results["R1"]["rows"].query("rank == 1").place.iloc[0]
    got = safe(followups.build("Which regions had the highest meningitis incidence in 2022?", calls, results))
    assert got[0] == f"How did notified meningitis cases change year by year in {top}?"
    assert got[1] == "Which health districts had the highest meningitis incidence in 2022?"
    # The question just asked is never suggested again.
    assert "Which regions had the highest meningitis incidence in 2022?" not in got


def test_in_french_after_a_french_question():
    calls, results = run(tools.rank_places, disease="Méningite", year=2022)
    top = results["R1"]["rows"].query("rank == 1").place.iloc[0]
    got = safe(followups.build("Quelles régions ont le plus de cas de méningite en 2022 ?", calls, results))
    assert got[0] == f"Comment les cas notifiés de méningite ont-ils évolué année par année à {top} ?"
    assert got[1] == "Quels districts sanitaires avaient l'incidence de méningite la plus élevée en 2022 ?"


def test_after_a_comparison_of_two_years_by_region_and_the_weekly_curves():
    calls, results = run(tools.compare_years, disease="Paludisme confirmé", year_a=2023, year_b=2024)
    got = safe(followups.build("How does confirmed malaria in 2024 compare with 2023?", calls, results))
    assert got == ["Compare malaria (confirmed) cases in 2023 and 2024 by region, up to the same week.",
                   "Show the weekly curves of malaria (confirmed) cases in 2023 and 2024."]


def test_after_a_weekly_curve_the_season_a_ranking_and_reporting():
    calls, results = run(tools.get_weekly_curve, disease="Méningite", years="2021-2022")
    got = safe(followups.build("Weekly meningitis cases in 2021 and 2022?", calls, results))
    assert got == ["What is the usual season of meningitis, and its peak week?", "Which regions had the highest meningitis incidence in 2022?",
                   "How complete was reporting by region in 2022?"]


def test_after_a_document_search_a_data_question_on_its_disease():
    calls = [{"tool": "search_documents", "args": {"query": "seuil épidémique méningite"}}]
    assert safe(followups.build("Quel est le seuil épidémique de la méningite ?", calls)) == [
        "Comment les cas notifiés de méningite ont-ils évolué année par année au niveau national ?",
        "Quelle est la saison habituelle de méningite, et sa semaine de pic ?"]
    other = [{"tool": "search_documents", "args": {"query": "IDSR case definitions"}}]
    assert followups.build("What are the IDSR case definitions?", other) == ["Which disease series do the data cover, and for which years?"]


def test_at_most_three_never_a_masked_value_and_nothing_without_tools():
    calls, results = [], {}
    for tool, kw in [(tools.get_disease_trend, {"disease": "Rougeole", "level": "region", "places": "Zinder"}),
                     (tools.rank_places, {"disease": "Méningite", "year": 2022, "level": "district", "measure": "deaths"}),
                     (tools.get_maternal_deaths, {"years": "2019-2021"})]:
        c, r = run(tool, **kw)
        calls += [{**x, "result_id": None} for x in c]
        results.update(r)
    got = safe(followups.build("Tell me about deaths", calls, results))
    assert 1 <= len(got) <= 3
    assert followups.build("Hello", []) == []
    assert followups.build("x", [{"tool": "publish_result", "args": {}}, {"tool": "figure_check_correction", "args": {}}]) == []
    # A disease the tools do not know gives nothing, rather than a question they cannot answer.
    assert followups.build("x", [{"tool": "get_disease_trend", "args": {"disease": "nothing known"}}]) == []
