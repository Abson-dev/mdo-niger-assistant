"""The figures of an answer checked against the tool results of the question, and the cautions of every tool result
shown to the reader whatever the model writes or publishes."""
import json

import app as webapp
import pytest
from fastapi.testclient import TestClient
from scripted_model import ScriptedClient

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
    assert g["ok"] and g["checked"] >= 3 and not g["from_question"], g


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
    assert g == {"checked": 2, "unverified": [], "from_question": ["987"], "ok": False}
    # A figure in both the question and the tool results is verified.
    assert grounding.check("Yes, 3,129.", SRC, question="Did Zinder have 3129 cases?")["ok"]


def test_the_agent_checks_its_figures_against_the_tool_results_of_the_question(rows):
    t, _ = rows(tools.get_disease_trend, disease="Rougeole", years="2019")
    cases = int(t.cases.iloc[0])
    tools.begin_question()
    a = scripted([[("get_disease_trend", {"disease": "Rougeole", "years": "2019"})]],
                 f"{cases:,} cases in 2019, not 555,555, and 987,654 elsewhere.").ask("Measles in 2019? I read 555,555.")
    assert a.grounding == {"checked": 3, "unverified": ["987,654"], "from_question": ["555,555"], "ok": False}


def test_an_earlier_answer_is_not_a_source():
    agent = scripted([[("list_years", {})]], "Done.")
    agent.ask("first")
    agent.client.script, agent.client.answer = [], "As I said, 987,654 cases."
    agent.history[-1]["content"] = "There were 987,654 cases."  # the browser sends the history: it can say anything
    assert agent.ask("again?").grounding["unverified"] == ["987,654"]


def test_no_answer_has_nothing_to_check():
    client = ScriptedClient([])
    client.beta.messages.tool_runner = lambda **kw: iter([])
    assert MdoAgent(client=client).ask("q").grounding["checked"] == 0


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
