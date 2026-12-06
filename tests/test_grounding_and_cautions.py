"""The figures of an answer checked against the tool results of the question, and the cautions of every tool result
shown to the reader whatever the model writes or publishes."""
import json

import app as webapp
import pytest
from fastapi.testclient import TestClient
from scripted_model import NS, ScriptedClient, usage

import ask
from mdo_agent import grounding, tools
from mdo_agent.agent import Answer, MdoAgent

SRC = ["result_id: R1\nyear,place,cases,deaths,incidence_per_100k\n2022,Zinder,3129,41,12.37\n2023,Zinder,2718281,0,41.44",
       "Rates per 100,000 population."]


def scripted(script, answer="Done."):
    return MdoAgent(client=ScriptedClient(script, answer))


# ---- The check of the figures -------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "En 2022, Zinder a notifié 3 129 cas (12,4 pour 100 000) et 41 décès.",
    "Zinder: 3,129 cases in 2022, 12.37 per 100,000; 2.72 million in 2023.",
    "2 718 281 cas en 2023, soit 41,4 pour 100 000.",
])
def test_figures_from_the_tools_are_found(answer):
    g = grounding.check(answer, SRC)
    assert g["ok"] and g["checked"] >= 2 and not g["from_question"], g


def test_an_invented_or_recomputed_figure_is_reported():
    g = grounding.check("Cases rose by 15.4%, to 3,129, against 42.0 elsewhere.", SRC)
    assert g["unverified"] == ["15.4", "42.0"] and not g["ok"]


def test_the_precision_written_is_the_precision_checked():
    assert grounding.check("12.4", SRC)["ok"] and not grounding.check("12.3", SRC)["ok"]
    assert grounding.check("41.44", SRC)["ok"] and not grounding.check("41.45", SRC)["ok"]


@pytest.mark.parametrize("answer", ["R1, t03_year_irr_long, hhh4", "3 régions sur 8", "en 2017 et 2024", "le 2024-10-27"])
def test_names_small_counts_years_and_dates_are_not_checked(answer):
    assert grounding.check(answer, [])["checked"] == 0


def test_the_question_is_not_a_source():
    g = grounding.check("Yes, there were 987 cases, and 3,129 in Zinder.", SRC, question="Were there 987 cases?")
    assert g == {"checked": 2, "skipped": 0, "unverified": [], "from_question": ["987"], "ok": False}
    # A figure in both the question and the tool results is verified.
    assert grounding.check("Yes, 3,129.", SRC, question="Did Zinder have 3129 cases?")["ok"]


def test_the_agent_checks_its_figures_against_the_tool_results_of_the_question(rows):
    t, _ = rows(tools.get_disease_trend, disease="Rougeole", years="2019")
    cases = int(t.cases.iloc[0])
    tools.begin_question()
    a = scripted([[("get_disease_trend", {"disease": "Rougeole", "years": "2019"})]],
                 f"{cases:,} cases in 2019, not 555,555, and 987,654 elsewhere.").ask("Measles in 2019? I read 555,555.")
    assert a.grounding == {"checked": 3, "skipped": 1, "unverified": ["987,654"], "from_question": ["555,555"], "ok": False}


def test_an_earlier_answer_is_not_a_source():
    agent = scripted([[("list_years", {})]], "Done.")
    agent.ask("first")
    agent.client.script, agent.client.answer = [], "As I said, 987,654 cases."
    agent.history[-1]["content"] = "There were 987,654 cases."  # the browser sends the history: it can say anything
    assert agent.ask("again?").grounding["unverified"] == ["987,654"]


def test_no_answer_has_nothing_to_check():
    client = ScriptedClient([])
    client.beta.messages.create = lambda **kw: NS(content=[], stop_reason="end_turn", usage=usage())
    assert MdoAgent(client=client).ask("q").grounding["checked"] == 0


def test_the_instructions_are_not_a_source():
    # The instructions count 25 disease series; the model must take a figure from a tool result, not from them.
    assert "25 disease series" in (tools.AGENT_DIR / "mdo_agent" / "system_prompt.md").read_text(encoding="utf-8")
    a = scripted([[("list_years", {})]], "The data hold 25 disease series.").ask("How many diseases?")
    assert a.grounding["unverified"] == ["25"]


# ---- How figures are read (input -> verdict) ---------------------------------------------------------------------

def verdict(answer: str, sources: list[str], question: str = "") -> str:
    g = grounding.check(answer, sources, question)
    return "found" if g["ok"] and g["checked"] else ("skipped" if g["ok"] else "not found")


def values(text: str) -> list[float]:
    return [cands[0][0] for _, cands in grounding.numbers(text)]


@pytest.mark.parametrize(("text", "expected"), [
    ("45.9pp", [45.9]), ("2.5M", [2.5e6]), ("2.5 M", [2.5e6]), ("1.2bn", [1.2e9]), ("1.2 bn", [1.2e9]), ("12k", [12e3]),
    ("En 2022 312 décès", [2022, 312]), ("1 234", [1234]), ("12 345 678", [12345678]), ("1,234", [1234]),
    ("3 129 109 cas", [3129109]), ("41,4", [41.4]), ("1,234.5", [1234.5]), ("15th week, t03, R1, hhh4", []),
])
def test_how_numbers_are_read(text, expected):
    assert values(text) == pytest.approx(expected)


@pytest.mark.parametrize(("answer", "sources", "expected"), [
    # Decimals cut before letters, scales with or without a space.
    ("45.9pp", ["result_id: R1\nchange_pp\n45.9"], "found"),
    ("2.5M people", ["result_id: R1\npopulation\n2500000"], "found"),
    ("1.2 bn", ["result_id: R1\nx\n1200000000"], "found"),
    # A year followed by a count is two numbers, not one grouped number.
    ("En 2022 312 décès", ["result_id: R1\nyear,deaths\n2022,312"], "found"),
    ("En 2022 312 décès", ["result_id: R1\nyear,deaths\n2023,2022312"], "not found"),
    # "12,000" and "4.000" are thousands first; the decimal reading needs a source written with the same decimals.
    ("12,000", ["result_id: R1\nx\n12.00"], "not found"),
    ("12,000", ["result_id: R1\nx\n12000"], "found"),
    ("4.000", ["result_id: R1\nx\n4"], "not found"),
    ("4.000", ["result_id: R1\nx\n4.000"], "found"),
    # A grouped number in a source is not split into its groups, and a CSV row is not read as one grouped number.
    ("255 households", ["There are 17,255 households."], "not found"),
    ("17,255 households", ["There are 17,255 households."], "found"),
    ("12,000", ["result_id: R1\na,b\n12,0"], "not found"),
    # Small whole numbers and years: checked when followed by % or a count noun.
    ("3 deaths", ["result_id: R1\ndeaths\n41"], "not found"),
    ("3 décès", ["result_id: R1\ndeaths\n3"], "found"),
    ("3 régions sur 8", [], "skipped"),
    ("5%", ["result_id: R1\ncases\n41"], "not found"),
    ("en 2015", [], "skipped"),
    ("2 010 ménages", [], "not found"),
    ("2,015 cases", [], "not found"),
    ("2015 cases", [], "not found"),
    # Sign: a negative number needs a negative source; an unsigned one may match by absolute value.
    ("-3.2", ["result_id: R1\nchange\n3.2"], "not found"),
    ("−3.2", ["result_id: R1\nchange\n-3.2"], "found"),
    ("a fall of 3.2 points", ["result_id: R1\nchange\n-3.2"], "found"),
    ("2017-2023 and COVID-19", ["result_id: R1\nyear\n19"], "found"),
    # A whole-number percentage matches a percent value or a fraction, not an unrelated count.
    ("41%", ["result_id: R1\nyear,place,cases,deaths\n2022,Zinder,3129,41"], "not found"),
    ("41%", ["result_id: R1\nplace,completeness_pct\nZinder,41.2"], "found"),
    ("41 %", ["result_id: R1\nplace,share\nZinder,0.41"], "found"),
    # The unit of a rate is not a figure to check.
    ("12.4 per 100,000", ["result_id: R1\nincidence_per_100k\n12.37"], "found"),
])
def test_figure_verdicts(answer, sources, expected):
    assert verdict(answer, sources) == expected


def test_skipped_figures_are_counted():
    g = grounding.check("En 2022, 3 régions sur 8 ont eu 3 129 cas pour 100 000.", SRC)
    assert g["ok"] and g["checked"] == 1 and g["skipped"] == 4


# ---- The cautions --------------------------------------------------------------------------------------------------

def test_cautions_of_every_tool_reach_the_reader_without_publishing():
    a = scripted([[("get_disease_trend", {"disease": "Paludisme confirmé", "years": "2019-2022"})],
                  [("get_maternal_deaths", {"years": "2019-2022"})],
                  [("get_disease_trend", {"disease": "Paludisme confirmé", "years": "2019-2022", "level": "region"})]],
                 "Malaria rose, without a word of caution.").ask("malaria and maternal deaths?")
    assert a.published is None
    assert any("changes definition" in c for c in a.caveats) and any("to 2021 only" in c for c in a.caveats)
    assert len(a.caveats) == len(set(a.caveats))


def test_cautions_of_an_empty_result_are_kept():
    a = scripted([[("get_disease_trend", {"disease": "Paludisme (femmes enceintes)", "years": "2020-2021"})]]).ask("2020?")
    assert any("missing for 2020 and 2021" in c for c in a.caveats)


def test_the_web_answer_carries_the_cautions_and_the_check():
    c = TestClient(webapp.create_app("", lambda: scripted([[("get_disease_trend", {"disease": "Paludisme confirmé", "years": "2019-2022"})],
                                                             [("list_years", {})]], "It is 987,654.")))
    events = [json.loads(line[6:]) for line in c.post("/api/chat/stream", json={"question": "malaria?"}).text.splitlines() if line.startswith("data: ")]
    last = events[-1]
    assert last["type"] == "answer" and last["published"] is None
    assert any("changes definition" in x for x in last["caveats"]) and last["grounding"]["unverified"] == ["987,654"]


def test_the_command_line_shows_the_cautions_and_the_unchecked_figures(capsys):
    a = Answer("It is 987,654.", caveats=["Partial year: 2024 stops at week 43."],
               grounding={"checked": 2, "unverified": ["987,654"], "from_question": ["555"], "ok": False})
    ask.show(a, sources=False)
    out = capsys.readouterr().out
    assert "2024 stops at week 43" in out and "check before use: 987,654" in out and "From the question, not checked: 555" in out
