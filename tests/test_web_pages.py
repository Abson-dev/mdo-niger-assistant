"""The parts of the web app taken from wfp-chad-data-assistant: the fixed example written without a model, the
information pages and the feedback on the answers."""
import json

import pytest
from webutil import scripted, signed_in, sse

from mdo_agent import example, tools


def no_model():
    raise AssertionError("the example must not create an agent")


def test_the_example_needs_no_model_and_every_figure_is_found(tmp_path):
    c = signed_in(tmp_path, no_model)
    r = c.post("/api/example").json()
    e = r["turn"]
    assert e["example"] and e["question"].startswith("How do meningitis cases in 2024") and e["text"].startswith("A fixed example")
    assert e["grounding"]["checked"] >= 10 and e["grounding"]["ok"], e["grounding"]
    assert [t["tool"] for t in e["tool_calls"]] == ["get_weekly_curve", "get_disease_trend", "compare_years", "publish_result"]
    chart = e["published"]["chart"]
    assert (chart["type"], chart["x"], chart["y"], chart["series"]) == ("line", "week", "cases", "year")
    assert e["provenance"]["model"].startswith("none") and e["provenance"]["data"]["mode"] == "demo"
    assert "notified cases, not true incidence" in e["text"] and "do not explain" in e["text"]
    assert any("2024 stops at week 43" in c for c in e["caveats"])
    # Kept as a chat of the account, titled as an example.
    assert c.get("/api/chats").json()[0]["title"].startswith("Example: ")
    assert c.get(f"/api/chats/{r['chat_id']}").json()["turns"][0]["example"]


def test_the_example_is_not_sent_to_the_model_as_history(tmp_path):
    seen = []

    def factory():
        from scripted_model import ScriptedClient

        from mdo_agent.agent import MdoAgent

        seen.append(MdoAgent(client=ScriptedClient([], "ok")))
        return seen[-1]

    c = signed_in(tmp_path, factory)
    chat_id = c.post("/api/example").json()["chat_id"]
    events = sse(c.post("/api/chat/stream", json={"question": "and in Zinder?", "chat_id": chat_id}))
    assert events[-1]["type"] == "answer" and events[-1]["chat_id"] == chat_id
    assert [m["content"] for m in seen[-1].client.calls[0]["messages"]] == ["and in Zinder?"]


def test_the_example_gives_masked_death_totals_as_ranges():
    e = example.build()
    trend = next(c for c in e["tool_calls"] if c["tool"] == "get_disease_trend")
    assert trend["args"]["through_week"] == 43 and trend["period"].startswith("2021-2024")
    # The demo deaths include masked district-weeks: every year gives a range, never an exact total.
    assert e["text"].count("district-weeks whose deaths are masked") == 4
    for line in [x for x in e["text"].splitlines() if x.startswith("- **")]:
        assert "between " in line and " deaths (the total includes " in line
    assert any("their exact value is not given" in c for c in e["caveats"])


def test_an_exact_death_total_is_written_as_such():
    import pandas as pd

    exact = pd.Series({"deaths": 12.0, "deaths_low": 12.0, "deaths_high": 12.0, "deaths_masked_cells": 0})
    ranged = pd.Series({"deaths": float("nan"), "deaths_low": 3.0, "deaths_high": 12.0, "deaths_masked_cells": 3})
    assert example._deaths(exact) == "12 deaths"
    assert example._deaths(ranged) == "between 3 and 12 deaths (the total includes 3 district-weeks whose deaths are masked)"


def test_the_example_does_not_count_against_the_daily_limit(tmp_path):
    c = signed_in(tmp_path, no_model)
    assert c.post("/api/example").status_code == 200
    assert c.get("/api/status").json()["usage"]["today"] == 0


def test_the_example_needs_an_account(tmp_path):
    c = signed_in(tmp_path, no_model)
    c.post("/api/logout")
    assert c.post("/api/example").status_code == 401


def test_the_example_waits_for_a_running_question(tmp_path):
    import threading

    from scripted_model import ScriptedClient

    from mdo_agent.agent import MdoAgent

    release, started = threading.Event(), threading.Event()

    class Slow(MdoAgent):
        def ask(self, question, on_event=None):
            started.set()
            release.wait(5)
            return super().ask(question, on_event)

    c = signed_in(tmp_path, lambda: Slow(client=ScriptedClient([])))
    t = threading.Thread(target=lambda: c.post("/api/chat/stream", json={"question": "first"}))
    t.start()
    assert started.wait(5)
    # The example and a question share the tools' state: one at a time.
    assert c.post("/api/example").status_code == 429
    release.set()
    t.join(5)
    assert not tools.PUBLISHED or tools.PUBLISHED[0]["result_id"]


# ---- The information pages --------------------------------------------------------------------------------

def test_about_gives_the_data_the_years_the_tables_and_the_tools(tmp_path):
    a = signed_in(tmp_path).get("/api/about").json()
    assert a["data"]["last_year"] == 2024 and a["data"]["synthetic"]
    assert len(a["years"]) == len(tools._table("years.csv")) and {"year", "last_week", "districts", "complete"} <= set(a["years"][0])
    assert {d["disease"] for d in a["diseases"]} == set(tools._table("disease_summary.csv").disease)
    assert any(d["english"] == "Meningitis" for d in a["diseases"])
    # Names and coverage only: no total of a disease on this page.
    assert not any(k.startswith("total") for d in a["diseases"] for k in d)
    names = {t["name"] for t in a["tables"]}
    assert {"annual.csv", "district_week.csv.gz", "years.csv"} <= names and "models/t03_year_irr_long.csv" in names
    assert all("{small}" not in t["holds"] for t in a["tables"])
    assert {t["name"] for t in a["tools"]} == {t.name for t in tools.TOOLS} and all(t["does"].endswith(".") for t in a["tools"])
    assert a["masking"] == {"below": tools.BELOW, "rule_version": tools.RULE_VERSION}
    assert a["limits"]["questions_per_day_per_user"] > 0 and a["agent"]["version"] == "0.1.0"
    assert a["documents"] is None  # no index of the reference documents in the tests' data folder


def test_about_gives_the_document_index_when_there_is_one(tmp_path, monkeypatch):
    import make_demo_documents

    make_demo_documents.build_index(tmp_path / "docs", tmp_path / "index.sqlite")
    monkeypatch.setenv("MDO_AGENT_DOCS_INDEX", str(tmp_path / "index.sqlite"))
    d = signed_in(tmp_path / "state").get("/api/about").json()["documents"]
    assert d["documents"] == 5 and d["skipped"] == 0 and len(d["manifest_fingerprint"]) == 12 and d["passages"] > 0


def test_about_needs_an_account(tmp_path):
    c = signed_in(tmp_path)
    c.post("/api/logout")
    assert c.get("/api/about").status_code == 401


def test_the_first_sentence_of_a_tool_description():
    import app as webapp

    assert webapp.first_sentence("Compare two years like for like: both are cut.\n\nGives cases") == "Compare two years like for like: both are cut."
    assert webapp.first_sentence("Weekly cases and deaths for one disease. reports_not_received counts") == "Weekly cases and deaths for one disease."


# ---- Feedback ---------------------------------------------------------------------------------------------

def test_feedback_is_kept_with_the_turn_and_on_this_computer(tmp_path):
    c = signed_in(tmp_path, scripted([[("list_years", {})]], "Ten years."))
    chat_id = sse(c.post("/api/chat/stream", json={"question": "years?"}))[-1]["chat_id"]
    r = c.post("/api/feedback", json={"chat_id": chat_id, "turn": 0, "rating": "down", "comment": "Missing the partial year."})
    assert r.json() == {"ok": True}
    rows = [json.loads(x) for x in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    # The question and answer come from the server's copy, not from the browser.
    assert rows[0]["rating"] == "down" and rows[0]["question"] == "years?" and rows[0]["answer"] == "Ten years."
    assert rows[0]["user"] == "ana@example.org" and rows[0]["tool_calls"][0]["tool"] == "list_years" and rows[0]["caveats"]
    assert c.get(f"/api/chats/{chat_id}").json()["turns"][0]["feedback"] == "down"


@pytest.mark.parametrize("body", [{"turn": 0, "rating": "maybe"}, {"turn": 0, "rating": "up", "comment": "x" * 1001},
                                  {"turn": 5, "rating": "up"}])
def test_feedback_refuses_a_bad_rating_a_long_comment_or_a_missing_turn(tmp_path, body):
    c = signed_in(tmp_path)
    chat_id = sse(c.post("/api/chat/stream", json={"question": "q"}))[-1]["chat_id"]
    assert c.post("/api/feedback", json={"chat_id": chat_id, **body}).status_code in (400, 404, 422)
    assert not (tmp_path / "feedback.jsonl").exists()
