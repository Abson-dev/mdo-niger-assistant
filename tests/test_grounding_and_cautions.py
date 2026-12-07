"""The figures of an answer checked against the tool results of the question, and the cautions of every tool result
shown to the reader whatever the model writes or publishes."""
import json

import app as webapp
import pytest
from fastapi.testclient import TestClient
from scripted_model import NS, ScriptedClient, usage

import ask
from mdo_agent import agent as agent_module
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
    assert g == grounding.empty() | {"checked": 2, "unverified": [], "from_question": ["987"], "ok": False}
    # A figure in both the question and the tool results is verified.
    assert grounding.check("Yes, 3,129.", SRC, question="Did Zinder have 3129 cases?")["ok"]


def test_the_agent_checks_its_figures_against_the_tool_results_of_the_question(rows):
    t, _ = rows(tools.get_disease_trend, disease="Rougeole", years="2019")
    cases = int(t.cases.iloc[0])
    tools.begin_question()
    a = scripted([[("get_disease_trend", {"disease": "Rougeole", "years": "2019"})]],
                 f"{cases:,} cases in 2019, not 555,555, and 987,654 elsewhere.").ask("Measles in 2019? I read 555,555.")
    assert a.grounding == grounding.empty() | {"checked": 3, "skipped": 1, "unverified": ["987,654"], "from_question": ["555,555"], "ok": False}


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


# ---- Direction of a change ----------------------------------------------------------------------------------------

# Two years of one place: cases fell, completeness rose; 2022 deaths are a range (masked weeks), 2023 deaths exact.
TREND = ["result_id: R1\nyear,place,cases,deaths,deaths_low,deaths_high,deaths_masked_cells,completeness_pct,incidence_per_100k\n"
         "2022,Zinder,3129,,41,53,3,87.5,12.37\n2023,Zinder,2718,12,12,12,0,91.2,10.4"]


def direction(answer: str, sources=TREND) -> str:
    g = grounding.check(answer, sources)
    if g["direction_mismatch"]:
        return "mismatch"
    return "agrees" if g["directions_checked"] else "not checked"


@pytest.mark.parametrize("answer", [
    "Cases rose from 3,129 in 2022 to 2,718 in 2023.",
    "Cases increased: from 3129 to 2718.",
    "Les cas ont augmenté, passant de 3 129 à 2 718.",
    "Les cas ont progressé de 3 129 en 2022 à 2 718 en 2023.",
    "Completeness fell from 87.5% to 91.2%.",
    "La complétude a baissé de 87,5 % à 91,2 %.",
    "La complétude est en recul : 87,5 % → 91,2 %.",
    "Cases: 3,129 -> 2,718, up on the year before.",
    "Completeness rose from 87.5% to 87.5%.",  # equal figures: neither a rise nor a fall
])
def test_a_direction_word_that_contradicts_the_figures_is_reported(answer):
    assert direction(answer) == "mismatch"


def test_the_mismatch_names_the_sentence_and_the_figures():
    g = grounding.check("Zinder had 3,129 cases in 2022. They rose from 3,129 to 2,718 in 2023. Completeness was 91.2%.", TREND)
    assert g["direction_mismatch"] == [{"sentence": "They rose from 3,129 to 2,718 in 2023.", "from": "3,129", "to": "2,718", "says": "rise"}]
    assert not g["ok"] and not g["unverified"] and g["directions_checked"] == 1


@pytest.mark.parametrize("answer", [
    "Cases fell from 3,129 in 2022 to 2,718 in 2023.",
    "Cases dropped from 3129 to 2718, down 13.1% on 2022.",
    "Les cas ont diminué de 3 129 à 2 718.",
    "La complétude est passée de 87,5 % à 91,2 %, en hausse.",
    "Completeness improved and grew from 87.5% to 91.2%.",
    "Incidence declined, 12.37 → 10.4 per 100,000.",
])
def test_a_direction_word_that_agrees_with_the_figures_passes(answer):
    assert direction(answer) == "agrees"


@pytest.mark.parametrize("answer", [
    # No word of direction, or words of both directions.
    "Cases went from 3,129 to 2,718.",
    "Up to week 43, cases went from 3,129 to 2,718.",
    "Cases fell from 3,129 to 2,718 while completeness rose.",
    # A chain of three figures, or two changes in one sentence.
    "Cases rose from 2,718 to 3,129 to 2,718.",
    "Cases rose from 2,718 to 3,129 and incidence fell from 12.37 to 10.4.",
    # A figure not found in the tool results.
    "Cases rose from 5,000 to 4,000.",
    # A negation.
    "Cases did not rise from 3,129 to 2,718.",
    # The size of a change, not its ends.
    "Une hausse de 91,2 à 87,5 %.",
])
def test_unclear_changes_are_not_checked(answer):
    assert direction(answer) == "not checked"


@pytest.mark.parametrize("answer", [
    # A death total that includes masked weeks is a range: its bounds are not the ends of a change.
    "Deaths fell in 2022: from 41 to 53 deaths, as the total includes masked weeks.",
    "Deaths fell, from 41 to 53.",
    "Les décès ont baissé : de 41 à 53 décès (semaines masquées).",
    "Deaths fell to between 41 and 53.",
])
def test_masked_death_ranges_are_never_read_as_a_change(answer):
    g = grounding.check(answer, TREND)
    assert not g["direction_mismatch"] and g["directions_checked"] == 0


def test_a_range_in_a_tool_line_is_a_range_too():
    head = ["result_id: R1\n# national 2022: cases=3129, deaths=41 to 53 (includes masked weeks), cfr_pct=1.31 to 1.69 (includes masked weeks)\n"
            "rank,place,cases\n1,Zinder,3129"]
    assert direction("Deaths fell from 41 to 53.", head) == "not checked"
    assert direction("Case fatality fell from 1.31% to 1.69%.", head) == "not checked"


def test_years_and_weeks_are_not_the_figures_of_a_change():
    for answer in ("Cases fell from 2022 to 2023.", "Cases fell from week 10 to week 20.", "Les cas ont baissé de la semaine 10 à 20."):
        g = grounding.check(answer, TREND)
        assert g["directions_checked"] == 0 and not g["direction_mismatch"], answer


def test_the_agent_reports_a_wrong_direction(rows):
    t, _ = rows(tools.get_disease_trend, disease="Rougeole", years="2021-2022")
    a, b = (int(t[t.year == y].cases.iloc[0]) for y in (2021, 2022))
    assert a != b
    wrong = "fell" if b > a else "rose"
    tools.begin_question()
    ans = scripted([[("get_disease_trend", {"disease": "Rougeole", "years": "2021-2022"})]],
                   f"Measles cases {wrong} from {a:,} in 2021 to {b:,} in 2022.").ask("Measles 2021-2022?")
    assert ans.grounding["direction_mismatch"][0]["says"] == ("fall" if wrong == "fell" else "rise") and not ans.grounding["ok"]


# ---- The correction asked of the model, once -----------------------------------------------------------------------

MEASLES = [[("get_disease_trend", {"disease": "Rougeole", "years": "2021-2022"})]]


def wrong_and_right():
    t = tools._table("annual.csv")
    c = t[(t.disease == "Rougeole") & (t.level == "national")].set_index("year").cases
    a, b = int(c[2021]), int(c[2022])
    up = b > a
    say = lambda word: f"Measles cases {word} from {a:,} in 2021 to {b:,} in 2022."  # noqa: E731
    return say("fell" if up else "rose"), say("rose" if up else "fell")


def corrections(answer) -> list[dict]:
    return [c for c in answer.tool_calls if c["tool"] == agent_module.CORRECTION]


def test_a_direction_mismatch_is_sent_back_once_and_the_corrected_answer_is_shown():
    wrong, right = wrong_and_right()
    agent = scripted(MEASLES, [wrong, right])
    a = agent.ask("Measles 2021-2022?")
    assert len(agent.client.calls) == 3  # the tool round, the answer, one correction
    assert a.text == right and a.grounding["ok"] and a.grounding["corrected"] is True
    request = agent.client.calls[-1]["messages"]
    assert request[-1]["content"].startswith("The automatic check of your answer") and "Call no tool" in request[-1]["content"]
    assert "says it" in request[-1]["content"] and request[-2] == {"role": "assistant", "content": wrong}
    assert corrections(a) == [{"tool": agent_module.CORRECTION, "args": {"flagged": 1, "applied": True}}]
    assert a.input_tokens == 30  # the correction is counted
    assert agent.history[-1]["content"] == right  # the conversation keeps the corrected answer only


def test_a_unit_mismatch_is_sent_back_too():
    wrong, right = wrong_and_right()
    count = right.split(" from ")[1].split(" in 2021")[0]
    pct = right.replace(f"{count} in 2021", f"{count}.0% in 2021")  # a count written as a percentage
    agent = scripted(MEASLES, [pct, right])
    a = agent.ask("Measles?")
    assert len(agent.client.calls) == 3 and a.text == right and a.grounding["corrected"]
    assert "only as a value of another unit" in agent.client.calls[-1]["messages"][-1]["content"]


def test_no_correction_without_a_mismatch_nor_for_figures_merely_not_found():
    _, right = wrong_and_right()
    agent = scripted(MEASLES, right)
    a = agent.ask("Measles?")
    assert len(agent.client.calls) == 2 and a.grounding["ok"] and "corrected" not in a.grounding and not corrections(a)
    agent = scripted(MEASLES, "There were 987,654 cases.")
    a = agent.ask("Measles?")
    assert a.grounding["unverified"] == ["987,654"] and len(agent.client.calls) == 2 and not corrections(a)


def test_the_correction_stays_within_the_limits(monkeypatch):
    wrong, right = wrong_and_right()
    # No model call left: the tool round and the answer use both.
    agent = MdoAgent(client=ScriptedClient(MEASLES, [wrong, right]), max_iterations=2)
    a = agent.ask("Measles?")
    assert len(agent.client.calls) == 2 and a.text == wrong and a.grounding["direction_mismatch"] and not corrections(a)
    # No time left: the question stops at its limit and asks for no correction.
    clock = iter([0.0, 1.0, 1e9, 1e9, 1e9, 1e9])
    monkeypatch.setattr(agent_module.time, "monotonic", lambda: next(clock))
    agent = scripted(MEASLES, [wrong, right])
    a = agent.ask("Measles?")
    assert len(agent.client.calls) == 2 and a.text.startswith(wrong) and "limit for one question" in a.text and not corrections(a)


def test_a_correction_that_is_not_a_plain_answer_keeps_the_first_answer_and_its_check():
    wrong, _ = wrong_and_right()
    client = ScriptedClient(MEASLES, wrong)
    plain = client.create

    def create(**kw):
        if str(kw["messages"][-1]["content"]).startswith("The automatic check"):
            client.calls.append(kw)
            return NS(content=[NS(type="tool_use", id="tx", name="list_years", input={})], stop_reason="tool_use", usage=usage())
        return plain(**kw)

    client.beta.messages.create = create
    a = MdoAgent(client=client).ask("Measles?")
    assert len(client.calls) == 3 and a.text == wrong and a.grounding["direction_mismatch"] and "corrected" not in a.grounding
    assert corrections(a) == [{"tool": agent_module.CORRECTION, "args": {"flagged": 1, "applied": False}}]


# ---- Units ----------------------------------------------------------------------------------------------------------

UNITS = ["result_id: R1\nweek,mean_cases,lowest,highest,completeness_pct,incidence_per_100k\n10,45.5,0.5,61,87.5,12.37",
         "result_id: R2\n# national 2022: cases=3129, deaths=41, cfr_pct=1.31\nrank,place,cases\n1,Zinder,3129"]


@pytest.mark.parametrize(("answer", "unit"), [
    # A percentage found only as a count, and a count found only as a percentage.
    ("Malaria was 45.5% of the cases.", "mismatch"),
    ("45,5 % des cas.", "mismatch"),
    ("A change of 45.5 points.", "mismatch"),
    ("87.5 households reported.", "mismatch"),
    ("1.31 deaths per case.", "mismatch"),
    # The same figures with their own unit.
    ("45.5 cases per week on average.", "ok"),
    ("Completeness was 87.5%.", "ok"),
    ("La complétude était de 87,5 pour cent.", "ok"),
    ("Case fatality was 1.31%.", "ok"),
    ("41 deaths and 3,129 cases.", "ok"),
    # A value of unknown unit: found, unit not checked.
    ("Incidence was 12.37%.", "not checked"),
])
def test_a_figure_found_only_as_another_unit_is_reported(answer, unit):
    g = grounding.check(answer, UNITS)
    got = "mismatch" if g["unit_mismatch"] else "not checked" if g["unit_not_checked"] else "ok"
    assert got == unit and not g["unverified"], g
    assert g["ok"] == (unit != "mismatch")


def test_a_fraction_of_a_count_column_is_not_a_percentage():
    # mean_cases 0.5 is half a case a week, not 50%.
    assert grounding.check("50% of weeks.", UNITS)["unverified"] == ["50"]
    assert grounding.check("50% of weeks.", ["result_id: R1\nplace,share\nZinder,0.5"])["ok"]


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
    assert last["grounding"]["direction_mismatch"] == [] and last["grounding"]["unit_mismatch"] == []


def test_the_command_line_shows_the_cautions_and_the_unchecked_figures(capsys):
    a = Answer("It is 987,654.", caveats=["Partial year: 2024 stops at week 43."],
               grounding={"checked": 2, "unverified": ["987,654"], "from_question": ["555"], "ok": False})
    ask.show(a, sources=False)
    out = capsys.readouterr().out
    assert "2024 stops at week 43" in out and "check before use: 987,654" in out and "From the question, not checked: 555" in out
    b = Answer("Cases rose from 9,000 to 8,000; 45.5% of them.", grounding=grounding.empty() | {
        "checked": 3, "unit_mismatch": ["45.5"], "ok": False,
        "direction_mismatch": [{"sentence": "Cases rose from 9,000 to 8,000", "from": "9,000", "to": "8,000", "says": "rise"}]})
    ask.show(b, sources=False)
    out = capsys.readouterr().out
    assert "another unit, check before use: 45.5" in out and "(9,000 to 8,000 is not a rise)" in out and "All 3" not in out
    ask.show(Answer("Fixed.", grounding=grounding.empty() | {"checked": 2, "corrected": True}), sources=False)
    out = capsys.readouterr().out
    assert "rewritten once after the check" in out and "All 2 figures checked" in out
