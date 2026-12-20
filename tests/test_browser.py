"""The browser client in a real browser, under the production Content-Security-Policy, with scripted model replies.
Skipped when Playwright or a browser is not available."""
import re
import socket
import tempfile
import threading
import time
from pathlib import Path

import app as webapp
import pytest
import uvicorn
from scripted_model import ScriptedClient
from webutil import PASSWORD, add

from mdo_agent import tools
from mdo_agent.agent import MdoAgent

sync_api = pytest.importorskip("playwright.sync_api")

CASES = {
    "plain": ([[("get_year_overview", {"year": 2022})], [("publish_result", {"result_id": "R1", "title": "All diseases, 2022"})]],
              "**Meningitis rose.** See `get_year_overview`.\n\n- First point\n- Second point\n\n| Check | Result |\n| --- | --- |\n| Cases | 10 |"),
    "curve": ([[("get_weekly_curve", {"disease": "Méningite", "years": "2021-2022"})],
               [("publish_result", {"result_id": "R1", "chart": "line", "x": "week", "y": "cases", "series": "year"})]], "Weekly."),
    "trend": ([[("get_disease_trend", {"disease": "Paludisme confirmé", "years": "2019-2022"})],
               [("publish_result", {"result_id": "R1", "chart": "line", "x": "year", "y": "incidence_per_100k"})]], "Yearly."),
    "rank": ([[("rank_places", {"disease": "Méningite", "year": 2022})],
              [("publish_result", {"result_id": "R1", "chart": "bar", "x": "place", "y": "incidence_per_100k"})]], "Bars."),
    "scatter": ([[("rank_places", {"disease": "Méningite", "year": 2022, "level": "district"})],
                 [("publish_result", {"result_id": "R1", "chart": "scatter", "x": "population", "y": "cases"})]], "Scatter."),
    "grid": ([[("get_weekly_curve", {"disease": "Méningite", "years": "2019-2023"})],
              [("publish_result", {"result_id": "R1", "chart": "heatmap", "x": "week", "y": "year", "series": "cases"})]], "Heatmap."),
    "map": ([[("rank_places", {"disease": "Méningite", "year": 2022})],
             [("publish_result", {"result_id": "R1", "chart": "map", "x": "place", "y": "incidence_per_100k"})]], "Map."),
    "unpublished": ([[("get_disease_trend", {"disease": "Paludisme confirmé", "years": "2019-2022"})], [("get_maternal_deaths", {"years": "2019-2022"})]],
                    "Two tables, nothing published."),
    "invented": ([[("get_year_overview", {"year": 2022})]], "It is 555,555, or rather 987,654."),
    "attack": ([], "<img src=x onerror=\"window.INJECTED=1\"> <script>window.INJECTED=1</script> **plain**"),
    "direction": ([[("get_disease_trend", {"disease": "Rougeole", "years": "2021-2022"})]], lambda: wrong_direction()),
    "fixed": ([[("get_disease_trend", {"disease": "Rougeole", "years": "2021-2022"})]], lambda: [wrong_direction(), right_direction()]),
    "documents": ([[("search_documents", {"query": "seuil épidémique méningite", "limit": 3})]],
                  "According to FHA 2019, Meningitis surveillance thresholds, p. 2, the epidemic threshold is 10 suspected cases per 100,000 "
                  "inhabitants in a week, in a district of more than 30,000 people."),
}


def right_direction() -> str:
    a = tools._table("annual.csv")
    t = a[(a.disease == "Rougeole") & (a.level == "national")].set_index("year").cases
    x, y = int(t[2021]), int(t[2022])
    return f"Measles cases {'rose' if y > x else 'fell'} from {x:,} in 2021 to {y:,} in 2022."


def wrong_direction() -> str:
    """Measles cases of the demo data, with the word of direction that contradicts them."""
    a = tools._table("annual.csv")
    t = a[(a.disease == "Rougeole") & (a.level == "national")].set_index("year").cases
    x, y = int(t[2021]), int(t[2022])
    return f"Measles cases {'fell' if y > x else 'rose'} from {x:,} in 2021 to {y:,} in 2022."


# The questions as the model received them, last last.
ASKED: list[str] = []


class Router(MdoAgent):
    def __init__(self):
        super().__init__(client=ScriptedClient([]))

    def ask(self, question, on_event=None):
        ASKED.append(question)
        # A question of no case (a follow-up suggested by the server) gets the plain answer.
        key = next((k for k in CASES if k in question), "plain")
        script, answer = CASES[key]
        self.client.script, self.client.answer = script, answer() if callable(answer) else answer
        return super().ask(question, on_event)


def serve(must_change=False):
    """A server with its own accounts in a temporary folder, and one account (ana@example.org)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    state = Path(tempfile.mkdtemp(prefix="mdo_browser_"))
    acc = add(webapp.open_accounts(state), must_change=must_change)
    server = uvicorn.Server(uvicorn.Config(webapp.create_app(acc, Router, state), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server, f"http://127.0.0.1:{port}"
        time.sleep(0.05)
    raise RuntimeError("server did not start")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = None
        for channel in ("chrome", "msedge"):
            try:
                b = p.chromium.launch(channel=channel, headless=True)
                break
            except Exception:  # not on this machine
                continue
        if b is None:
            pytest.skip("No Chrome or Edge available")
        yield b
        b.close()


@pytest.fixture
def page(browser):
    server, url = serve()
    context = browser.new_context(accept_downloads=True, viewport={"width": 1280, "height": 900})
    p = context.new_page()
    p.problems, p.outside = [], []
    p.on("pageerror", lambda e: p.problems.append(str(e)))
    # /logo is absent in the tests by design: the app hides the image.
    p.on("console", lambda m: p.problems.append(m.text) if m.type == "error" and "404" not in m.text else None)
    p.on("request", lambda r: p.outside.append(r.url) if not r.url.startswith((url, "data:", "blob:")) else None)
    p.goto(url)
    sign_in(p)
    p.locator("#examples .example").first.wait_for()
    yield p
    context.close()
    server.should_exit = True


def sign_in(p, password=PASSWORD):
    p.wait_for_selector("#lock:not([hidden])")
    p.fill("#email", "ana@example.org")
    p.fill("#password", password)
    p.click("#lock button[type=submit]")


def ask(p, question):
    turns = p.locator(".turn .a").count()
    p.fill("#question", question)
    p.press("#question", "Enter")
    # Not wait_for_function: it polls with eval, which the app's Content-Security-Policy rightly blocks.
    p.locator(".turn .a").nth(turns).wait_for(timeout=15000)
    return p.locator(".turn").last


def test_home_page_shows_examples_and_the_synthetic_label(page):
    assert page.locator(".example").count() == 4
    assert "Ana Test" in page.locator("#who").text_content()
    assert page.locator("#welcome").is_visible()
    assert "diseases" in page.locator("#kicker").text_content()
    if "SYNTHETIC" in (page.locator("#banner").text_content() or ""):
        assert page.locator("#banner").is_visible()
    assert not page.locator("#logo").is_visible()
    # The assistant's own logo: in the side bar and as the tab icon, served by the app under its security policy.
    assert page.locator(".brand-logo").is_visible() and page.locator(".brand-logo").evaluate("e => e.naturalWidth") > 0
    assert page.locator("link[rel=icon]").get_attribute("href") == "/static/logo.svg"


@pytest.mark.parametrize("question", ["curve", "trend", "rank", "scatter", "grid", "map"])
def test_every_chart_type_draws(page, question):
    turn = ask(page, question)
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    assert turn.locator(".chart svg path, .chart svg rect").count() > 0
    assert not page.problems and not page.outside


def test_the_map_has_a_shape_per_region(page):
    turn = ask(page, "map")
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    assert turn.locator(".chart svg path[aria-roledescription='geoshape']").count() == 8


def test_cautions_are_shown_under_the_result(page):
    turn = ask(page, "trend")
    assert "changes definition" in turn.locator(".caveats").text_content()


def test_cautions_are_shown_when_nothing_is_published(page):
    turn = ask(page, "unpublished")
    text = turn.locator(".caveats").text_content()
    assert turn.locator(".result").count() == 0 and "changes definition" in text and "to 2021 only" in text


def test_unchecked_figures_are_flagged(page):
    turn = ask(page, "invented: is it 555,555?")
    assert "987,654" in turn.locator(".grounding.warn").text_content()
    assert "555,555" in turn.locator(".grounding.question").text_content()
    plain = ask(page, "plain")
    assert plain.locator(".grounding.warn, .grounding.question").count() == 0
    # The figures that were not checked are counted in the message, not hidden behind "all found".
    assert "1 not checked" in plain.locator(".grounding.ok").text_content()


def test_a_change_that_contradicts_its_word_is_flagged(page):
    turn = ask(page, "direction")
    text = turn.locator(".grounding.direction").text_content()
    assert "direction does not match" in text and "from" in text
    assert turn.locator(".grounding.ok").count() == 0


def test_a_corrected_answer_says_so(page):
    turn = ask(page, "fixed")
    assert "rewritten once" in turn.locator(".grounding.corrected").text_content()
    assert turn.locator(".grounding.ok").count() == 1 and turn.locator(".grounding.direction").count() == 0
    turn.locator(".sources summary").click()
    assert "figure_check_correction" in turn.locator(".sources").text_content()


def test_answer_text_is_rendered_safely(page):
    turn = ask(page, "attack")
    assert turn.locator(".answer-text img, .answer-text script").count() == 0
    assert "<img" in turn.locator(".answer-text").text_content()
    assert turn.locator(".answer-text strong").text_content() == "plain"
    assert page.evaluate("window.INJECTED") is None


def test_years_are_not_formatted_as_thousands(page):
    turn = ask(page, "trend")
    assert "2,019" not in turn.locator("table.data").text_content() and "2019" in turn.locator("table.data").text_content()


def test_table_filter_sort_and_csv(page):
    turn = ask(page, "plain")
    assert turn.locator(".answer-text table.md").count() == 1 and turn.locator(".answer-text code").text_content() == "get_year_overview"
    total = turn.locator("table.data tbody tr").count()
    turn.locator(".table-bar input").fill("Méningite")
    assert turn.locator("table.data tbody tr").count() == 1 < total
    with page.expect_download() as d:
        turn.locator(".table-bar .small").click()
    assert d.value.suggested_filename.endswith(".csv")
    text = Path(d.value.path()).read_text(encoding="utf-8-sig")
    assert text.count("\n") == 1 and "Méningite" in text


def test_every_answer_and_published_table_shows_where_it_comes_from(page):
    turn = ask(page, "trend")
    under_table = turn.locator(".result .provenance").text_content()
    assert "Source: R1 get_disease_trend" in under_table and "2019-2022" in under_table and "Data: demo tables (synthetic)" in under_table
    under_answer = turn.locator(".a > .provenance").text_content()
    assert re.search(r"project outputs [0-9a-f]{12}", under_answer) and "Assistant 0.1.0, commit " in under_answer
    turn.locator(".sources summary").click()
    assert "(2019-2022)" in turn.locator(".sources").text_content()


def test_sources_list_the_tool_calls(page):
    turn = ask(page, "plain")
    turn.locator(".sources summary").click()
    assert "get_year_overview" in turn.locator(".sources").text_content()
    assert page.locator("#tool-count").text_content() == "2"


def test_history_survives_a_reload(page):
    ask(page, "plain")
    # The list comes back from the server just after the answer is drawn.
    page.wait_for_selector(".history li")
    assert page.locator(".history li").count() == 1
    page.reload()
    page.wait_for_selector(".history li")
    page.locator(".history li button").first.click()
    # The chat comes from the server: wait for it before counting.
    page.locator(".turn").first.wait_for()
    assert page.locator(".turn").count() == 1
    assert page.evaluate("Object.keys(localStorage).length") == 0


def test_chats_come_back_after_signing_in_again_and_can_be_deleted(page):
    ask(page, "plain")
    page.click("#sign-out")
    sign_in(page)
    page.wait_for_selector(".history li")
    page.locator(".history li button").first.click()
    page.locator(".turn").first.wait_for()
    assert page.locator(".turn").count() == 1
    page.once("dialog", lambda d: d.accept())
    page.locator(".history li .delete").first.click()
    page.wait_for_selector(".history li", state="detached")
    assert page.locator("#welcome").is_visible() and not page.problems


def test_feedback_on_an_answer_and_the_usage_line(page):
    turn = ask(page, "plain")
    turn.locator(".feedback .rate").nth(1).click()
    turn.locator(".feedback textarea").fill("The partial year is missing.")
    turn.locator(".feedback .small").click()
    page.locator(".feedback .muted").wait_for()
    assert "saved" in turn.locator(".feedback").text_content()
    page.locator("#usage", has_text="Questions today: 1 of").wait_for()


def test_the_welcome_page_warns_and_opens_the_example(page):
    caution = page.locator(".caution").text_content()
    assert "notified cases" in caution and "not incidence" in caution and "masked" in caution
    assert page.locator(".welcome-links button").count() == 3
    assert re.match(r"Questions today: 0 of \d+", page.locator("#usage").text_content())
    page.locator(".welcome-links [data-open=example]").click()
    page.locator(".turn .example-tag").wait_for()
    # The list comes back from the server just after the answer is drawn.
    page.wait_for_selector(".history li")
    assert page.locator(".history li").count() == 1


def test_the_example_shows_without_a_model(page):
    page.locator(".side-nav [data-open=example]").click()
    turn = page.locator(".turn").last
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    assert turn.locator(".example-tag").count() == 1 and turn.locator(".grounding.ok").count() == 1
    assert "district-weeks whose deaths are masked" in turn.locator(".answer-text").text_content()
    assert "SYNTHETIC" in turn.locator(".caveats").text_content()
    assert page.locator(".history li").count() == 1 and page.locator("#tool-count").text_content() == "4"
    assert not page.problems and not page.outside


def test_new_chat_starts_empty(page):
    ask(page, "plain")
    page.click("#new-chat")
    assert page.locator(".turn").count() == 0 and page.locator("#welcome").is_visible()


def test_no_horizontal_scroll_on_a_phone(page):
    page.set_viewport_size({"width": 390, "height": 800})
    ask(page, "curve")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_sign_in_a_temporary_password_and_sign_out(browser):
    server, url = serve(must_change=True)
    context = browser.new_context()
    p = context.new_page()
    p.goto(url)
    assert p.locator(".lock-logo").evaluate("e => e.complete && e.naturalWidth > 0")
    sign_in(p, password="wrong-password")
    p.locator("#lock-error:not(:empty)").wait_for()
    assert not p.locator("#app").is_visible()
    sign_in(p)
    p.wait_for_selector("#change:not([hidden])")
    assert p.locator("#change-cancel").is_hidden() and not p.locator("#app").is_visible()
    p.fill("#pw-current", PASSWORD)
    p.fill("#pw-new", "A-much-better-pass-7")
    p.fill("#pw-again", "A-different-pass-8")
    p.click("#change button[type=submit]")
    assert "differ" in p.locator("#change-error").text_content()
    p.fill("#pw-again", "A-much-better-pass-7")
    p.click("#change button[type=submit]")
    p.wait_for_selector("#app:not([hidden])")
    p.click("#sign-out")
    p.wait_for_selector("#lock:not([hidden])")
    assert p.locator(".turn").count() == 0
    context.close()
    server.should_exit = True


def test_how_it_works_and_years_pages(page):
    page.locator(".side-nav [data-open=how]").click()
    page.locator("#info-body h2").wait_for()
    assert page.locator("#info-body h2").text_content() == "How it works" and page.locator("#welcome").is_hidden()
    assert page.locator("#info-body [data-fill=last_week_of_last_year]").text_content() == "43"
    assert "provisional small-count rule" in page.locator("#info-body").text_content()
    page.locator(".side-nav [data-open=years]").click()
    page.locator("#info-body table").first.wait_for()
    body = page.locator("#info-body").text_content()
    assert page.locator("#info-body h2").text_content() == "Years and data"
    assert page.locator("#info-body table").first.locator("tbody tr").count() == 10 and "no, partial" in body
    assert "compare_years" in body and "district_week.csv.gz" in body and "Assistant version" in body and "SYNTHETIC" in body
    page.click("#info-back")
    assert page.locator("#info").is_hidden() and page.locator("#welcome").is_visible()
    assert not page.problems and not page.outside


def test_the_documents_cited_are_listed_with_a_link_to_their_source(page, tmp_path, monkeypatch):
    import make_demo_documents

    make_demo_documents.build_index(tmp_path / "docs", tmp_path / "index.sqlite")
    monkeypatch.setenv("MDO_AGENT_DOCS_INDEX", str(tmp_path / "index.sqlite"))
    turn = ask(page, "documents")
    box = turn.locator(".documents-cited")
    assert box.locator("h4").text_content() == "Documents cited"
    link = box.locator("ul a").first
    assert link.text_content() == "Meningitis surveillance thresholds (invented fixture)" and link.get_attribute("href") == "https://example.org/fixtures/fix-001.pdf"
    assert link.get_attribute("target") == "_blank" and link.get_attribute("rel") == "noopener noreferrer"
    assert "2019, p. 2" in box.locator("ul li").first.text_content()
    assert box.locator(".documents-other summary").count() == 1  # the other passages read, folded
    assert "30,000" in turn.locator(".grounding.documents").text_content() and turn.locator(".grounding.ok").count() == 1
    assert "Documents: index built" in turn.locator(".provenance").last.text_content()
    assert turn.locator("a[href^='javascript']").count() == 0 and not page.problems and not page.outside


def download_report(page, turn):
    with page.expect_download() as d:
        turn.locator(".answer-actions button").click()
    return d.value.suggested_filename, Path(d.value.path()).read_text(encoding="utf-8-sig")


def test_the_answer_downloads_as_one_standalone_html_file(page, tmp_path):
    turn = ask(page, "curve")
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    name, html = download_report(page, turn)
    assert re.fullmatch(r"mdo-niger-answer-\d{4}-\d{2}-\d{2}-1\.html", name)
    assert html.startswith("<!DOCTYPE html>")
    assert """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">""" in html
    assert "<script" not in html.lower() and "<link" not in html.lower() and "src=" not in html
    # The chart on screen as inline SVG, the whole table, the cautions, the figure check, the provenance, the tool calls.
    assert html.count("<svg") == 1 and "SYNTHETIC DEMO DATA" in html and "curve" in html
    for part in ("Answer", "Cautions", "Figure check", "Provenance", "Tool calls", "get_weekly_curve", "Source: R1 get_weekly_curve", "Data: demo tables (synthetic)"):
        assert part in html, part
    rows = page.locator(".turn").last.locator("table.data tbody tr").count()
    assert html.count("<tr>") == rows + 1
    # It opens offline, with nothing loaded from anywhere.
    path = tmp_path / name
    path.write_text(html, encoding="utf-8")
    offline = page.context.new_page()
    requests = []
    offline.on("request", lambda r: requests.append(r.url) if not r.url.startswith("file:") else None)
    offline.goto(path.as_uri())
    assert offline.locator("h1").text_content() == "curve" and offline.locator("svg").count() == 1 and not requests
    offline.close()


def test_the_report_escapes_the_answer(page, tmp_path):
    turn = ask(page, "attack")
    _, html = download_report(page, turn)
    assert "<img" not in html and "&lt;img src=x" in html and "&lt;script&gt;" in html and "<strong>plain</strong>" in html
    path = tmp_path / "attack.html"
    path.write_text(html, encoding="utf-8")
    offline = page.context.new_page()
    offline.goto(path.as_uri())
    assert offline.evaluate("window.INJECTED") is None and offline.locator(".banner").is_visible()
    offline.close()


def test_follow_up_questions_are_buttons_that_ask_them(page):
    turn = ask(page, "rank")
    buttons = turn.locator(".followups .followup")
    assert 2 <= buttons.count() <= 3
    question = buttons.first.text_content()
    assert question.startswith("How did notified meningitis cases change year by year in ")
    buttons.first.click()
    page.locator(".turn .a").nth(1).wait_for(timeout=15000)
    assert page.locator(".turn").last.locator(".q").text_content() == question and ASKED[-1] == question
    assert not page.problems and not page.outside


def test_at_opens_the_places_and_the_place_goes_with_the_question(page):
    box = page.locator("#question")
    box.click()
    box.press_sequentially("plain in @zin")
    menu = page.locator("#place-menu")
    menu.wait_for()
    assert menu.locator("li").first.locator(".place-name").text_content() == "Zinder"
    assert box.get_attribute("aria-expanded") == "true"
    box.press("ArrowDown")
    assert "Zinder" in menu.locator("li.active .place-name").text_content() and menu.locator("li.active .place-level").text_content().startswith("health district")
    box.press("ArrowUp")
    box.press("Enter")
    assert menu.is_hidden() and box.input_value() == "plain in Zinder "
    assert page.locator("#place-chip .chip").text_content().startswith("Place: Zinder (region)")
    # Accents ignored, Escape closes, Tab picks.
    box.press_sequentially("@tillaberi")
    # The list follows each key after the places are loaded: wait for the last one.
    menu.locator("li.active", has_text="Tillabéri").wait_for()
    assert menu.locator("li .place-name").first.text_content() == "Tillabéri"
    box.press("Escape")
    assert menu.is_hidden() and box.input_value().endswith("@tillaberi")
    box.press("Backspace")
    menu.wait_for()
    box.press("Tab")
    assert box.input_value() == "plain in Zinder Tillabéri " and "Tillabéri" in page.locator("#place-chip").text_content()
    # The chip can be removed; the last place picked is the one sent.
    page.locator("#place-chip .chip-remove").click()
    assert page.locator("#place-chip").is_hidden()
    box.press_sequentially("@zinder c")
    menu.locator("li.active", has_text="Zinder Centre").wait_for()
    box.press("Enter")
    box.press("Enter")
    turn = page.locator(".turn").last
    turn.locator(".a").wait_for(timeout=15000)
    assert ASKED[-1] == "[Place selected: Zinder Centre (health district)]\nplain in Zinder Tillabéri Zinder Centre"
    assert turn.locator(".q").text_content() == "plain in Zinder Tillabéri Zinder Centre"
    assert turn.locator(".place-tag").text_content() == "Place selected: Zinder Centre (health district)"
    assert page.locator("#place-chip").is_hidden() and not page.problems and not page.outside
