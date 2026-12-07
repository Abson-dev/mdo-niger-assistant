"""Where each answer and each published table comes from: the version of the data (build date, fingerprint of the
project's outputs, mode) and of the assistant (version, commit), the tool, arguments and period of each table. Also the
refusal of a line over years that ends on a partial year, for tables without a partial_year column (audit A2)."""
import json
import re
import tempfile
from pathlib import Path

import make_demo_data
import pandas as pd
import pytest
from scripted_model import ScriptedClient
from webutil import signed_in

import ask
from build_agent_data import APP, PROCESSED, build
from mdo_agent import provenance, results, tools
from mdo_agent.agent import MdoAgent


def rid(rows, tool, **kw):
    return rows(tool, **kw)[1].split()[1]


# ---- The version of the data, recorded by the build ------------------------------------------------------------------

@pytest.fixture(scope="module")
def built():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_demo_data.make_project(root / "project")
        yield root, build(root / "project", root / "out", synthetic=True)


def test_the_build_records_a_fingerprint_of_the_project_outputs_and_the_commit(built):
    root, info = built
    assert re.fullmatch(r"[0-9a-f]{64}", info["source_fingerprint"]) and info["source_files"] >= len(PROCESSED) + len(APP)
    assert info["assistant_commit"] == provenance.assistant_commit() and info["assistant_commit"]
    assert info["assistant_version"] == "0.1.0"
    # Exactly the files the build read: the processed and app tables, the model tables found, the region map.
    project = root / "project"
    files = ([project / "data" / "processed" / f"{n}.csv" for n in PROCESSED] + [project / "app" / "data" / f"{n}.csv" for n in APP]
             + [project / "analysis" / "output" / "tables" / f"{n}.csv" for n in info["model_tables"]])
    geo = project / "data" / "processed" / "regions.geojson"
    files += [geo] if geo.exists() else []
    assert info["source_files"] == len(files) and provenance.fingerprint(files, project) == info["source_fingerprint"]


def test_the_fingerprint_follows_every_change_of_the_files(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x\n1\n"), b.write_text("y\n2\n")
    first = provenance.fingerprint([a, b], tmp_path)
    assert provenance.fingerprint([b, a], tmp_path) == first  # the order of the list does not matter
    assert provenance.fingerprint([a], tmp_path) != first  # a file removed
    b.write_text("y\n3\n")
    changed = provenance.fingerprint([a, b], tmp_path)
    assert changed != first  # a file changed
    c = b.rename(tmp_path / "c.csv")
    assert provenance.fingerprint([a, c], tmp_path) != changed  # a file renamed


def test_tables_built_before_hold_no_fingerprint_and_say_so():
    d = provenance.data_version({"synthetic": False, "built_at": "2026-11-04T10:00:00+00:00", "first_year": 2015, "last_year": 2024,
                                 "last_week_of_last_year": 43, "mask_rule_version": 2})
    assert d["mode"] == "real" and d["source_fingerprint"].startswith("not recorded") and d["built_by_commit"] == "not recorded"
    assert d["coverage"] == "2015-2024 (2024 to week 43)"
    assert provenance.data_version(None)["mode"] == "unknown"


def test_the_provenance_holds_names_dates_hashes_and_versions_only():
    pv = tools.answer_provenance()
    assert set(pv) == {"data", "assistant", "documents"} and set(pv["assistant"]) == {"version", "commit"}
    assert pv["documents"] == {"index": "not built"}  # no index of the reference documents in the tests' data folder
    assert set(pv["data"]) == {"mode", "built_at", "source_fingerprint", "built_by_commit", "mask_rule_version", "coverage"}
    assert pv["data"]["mode"] == "demo" and re.fullmatch(r"[0-9a-f]{12}", pv["data"]["source_fingerprint"])
    line = provenance.describe(pv)
    assert line.startswith("Data: demo tables (synthetic), 2015-2024 (2024 to week 43), built ") and "Assistant 0.1.0, commit " in line


def test_the_provenance_names_the_document_index_when_there_is_one():
    pv = provenance.for_answer(None, {"built_at": "2026-12-07T05:00:00+00:00", "manifest_fingerprint": "abcdef123456", "documents": 160, "skipped": 5,
                                      "passages": 41000})
    assert pv["documents"] == {"index": "built", "built_at": "2026-12-07T05:00:00+00:00", "manifest_fingerprint": "abcdef123456", "documents": 160,
                               "passages": 41000}
    pv["data"] = provenance.data_version({"built_at": "2026-12-01", "first_year": 2015, "last_year": 2024})
    assert provenance.describe(pv).endswith(" · Documents: index built 2026-12-07, manifest abcdef123456, 160 documents")


# ---- The period of each table ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("frame", "expected"), [
    (pd.DataFrame({"year": [2019, 2020, 2021, 2022], "cases": [1, 2, 3, 4]}), "2019-2022"),
    (pd.DataFrame({"year": [2017, 2019], "cases": [1, 2]}), "2017, 2019"),
    (pd.DataFrame({"year": [2022, 2023, 2024], "through_week": [52, 52, 43], "partial_year": [False, False, True]}), "2022-2024, partial: 2024 to week 43"),
    (pd.DataFrame({"year": [2023, 2024], "through_week": [43, 43], "partial_year": [False, False]}), "2023-2024, to week 43"),
    (pd.DataFrame({"place": ["Niger"], "weeks_compared": ["1-43"], "cases_2023": [1], "cases_2024": [2]}), "2023-2024, weeks 1-43"),
    (pd.DataFrame({"year": [2022, 2022], "week": [10, 14]}), "2022, weeks 10-14"),
    (pd.DataFrame({"Disease": ["x"], "Year": [2024]}), "2024"),
    (pd.DataFrame({"place": ["Zinder"]}), "not stated"),
])
def test_the_period_of_a_table(frame, expected):
    assert provenance.period(frame) == expected


def test_each_tool_call_and_publication_carries_its_result_and_period(rows):
    r = rid(rows, tools.get_disease_trend, disease="Rougeole", years="2019-2022")
    assert tools.TRACE[-1]["result_id"] == r and tools.TRACE[-1]["period"] == "2019-2022"
    assert tools.publish_result.call({"result_id": r, "chart": "line", "x": "year", "y": "cases"}).startswith("Published")
    assert tools.PUBLISHED[0]["source"] == {"tool": "get_disease_trend", "args": {"disease": "Rougeole", "level": "national", "years": "2019-2022"},
                                         "period": "2019-2022"}


# ---- Every answer shows it ---------------------------------------------------------------------------------------------

def scripted(script, answer="Done."):
    return MdoAgent(client=ScriptedClient(script, answer))


def test_every_answer_carries_its_provenance():
    a = scripted([[("compare_years", {"disease": "Rougeole", "year_a": 2023, "year_b": 2024})]]).ask("measles?")
    assert a.provenance == tools.answer_provenance()
    (call,) = a.tool_calls
    assert call["result_id"] == "R1" and call["period"] == "2023-2024, weeks 1-43"


def test_the_web_answer_carries_the_provenance(tmp_path):
    c = signed_in(tmp_path, lambda: scripted([[("list_years", {})]], "Done."))
    events = [json.loads(line[6:]) for line in c.post("/api/chat/stream", json={"question": "years?"}).text.splitlines() if line.startswith("data: ")]
    last = events[-1]
    assert last["provenance"]["data"]["mode"] == "demo" and last["tool_calls"][0]["period"] == "2015-2024"
    assert last["published"]["source"]["period"] == "2015-2024"
    assert c.get("/api/status").json()["data"]["source_fingerprint"]


def test_the_command_line_shows_the_tables_and_the_versions(capsys):
    a = scripted([[("get_disease_trend", {"disease": "Rougeole", "years": "2019-2022"})]]).ask("measles?")
    ask.show(a, sources=False)
    out = capsys.readouterr().out
    assert "R1 get_disease_trend(disease='Rougeole', level='national', years='2019-2022'): 2019-2022" in out
    assert "Data: demo tables (synthetic)" in out and "Assistant 0.1.0, commit" in out


# ---- A line over years that ends on a partial year, without a partial_year column --------------------------------------

def test_a_partial_year_is_refused_for_tables_without_a_partial_year_column(rows):
    alerts = rid(rows, tools.get_meningitis_alerts, years="2022-2024", by="year")
    assert "partial" not in " ".join(map(str, tools.RESULTS[alerts]["rows"].columns))
    out = tools.publish_result.call({"result_id": alerts, "chart": "line", "x": "year", "y": "district_weeks"})
    assert "partial year (2024 stops at week 43)" in out and not tools.PUBLISHED
    reporting = rid(rows, tools.get_reporting, years="2022-2024")
    assert "partial year" in tools.publish_result.call({"result_id": reporting, "chart": "line", "x": "year", "y": "completeness_pct"})
    # Without the partial year, or as a table or bars, it is published.
    full = rid(rows, tools.get_meningitis_alerts, years="2021-2023", by="year")
    assert tools.publish_result.call({"result_id": full, "chart": "line", "x": "year", "y": "district_weeks"}).startswith("Published")
    assert tools.publish_result.call({"result_id": alerts, "chart": "table"}).startswith("Published")


def test_columns_a_partial_year_does_not_cut_short_and_model_estimates_are_published(rows):
    years = rid(rows, tools.list_years)
    assert tools.publish_result.call({"result_id": years, "chart": "line", "x": "year", "y": "population"}).startswith("Published")
    model = rid(rows, tools.get_model_result, table="t03_year_irr_long", term="Meningitis")
    assert 2024 in set(tools.RESULTS[model]["rows"].year)
    assert tools.publish_result.call({"result_id": model, "chart": "line", "x": "year", "y": "irr"}).startswith("Published")


def test_the_check_needs_the_partial_years_to_refuse():
    df = pd.DataFrame({"year": [2022, 2023, 2024], "alert_weeks": [3, 4, 1]})
    limits = {"max_series": 8}
    results.check_chart(df, "line", "year", "alert_weeks", "", limits, set())
    with pytest.raises(results.PublishError, match="2024 stops at week 43"):
        results.check_chart(df, "line", "year", "alert_weeks", "", limits, set(), {2024: 43})
    # An empty value for the partial year is not plotted: the line ends on a complete year.
    results.check_chart(df.assign(alert_weeks=[3, 4, None]), "line", "year", "alert_weeks", "", limits, set(), {2024: 43})
