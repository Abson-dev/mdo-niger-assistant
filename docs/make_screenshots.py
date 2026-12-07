"""The README screenshots, on the invented system of demo/make_demo_data.py with scripted replies: real figures must
never appear here. No surveillance data, no API key, no agreement file.

    python docs/make_screenshots.py

Needs the packages of requirements-dev.txt (Playwright) and Chrome, Edge or Playwright's Chromium. The figures in the
scripted answers are those the tools return on the invented system, so the figure check finds them.
"""
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "web", REPO / "tests", REPO / "demo"):
    sys.path.insert(0, str(p))
# A throwaway folder for the accounts, the invented tables and the outputs: nothing here touches this computer's
# accounts or data, and the agreement file is never read.
ROOT = Path(tempfile.mkdtemp(prefix="mdo_screens_"))
for key in ("MDO_AGENT_PROVIDER", "MDO_AGENT_MODEL", "MDO_AGENT_BASE_URL", "MDO_AGENT_API_KEY_ENV"):
    os.environ.pop(key, None)
os.environ["MDO_AGENT_STATE"] = str(ROOT / "state")
os.environ["MDO_AGREEMENT"] = str(ROOT / "no_agreement.json")

import make_demo_data  # noqa: E402

make_demo_data.build(ROOT / "data")
os.environ["MDO_AGENT_DATA"] = str(ROOT / "data")

import app as webapp  # noqa: E402
import uvicorn  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from scripted_model import ScriptedClient  # noqa: E402
from webutil import PASSWORD, add  # noqa: E402

from mdo_agent import tools  # noqa: E402
from mdo_agent.agent import MdoAgent  # noqa: E402

assert tools.build_info()["synthetic"], "Screenshots are taken on the invented data only."
# The replies are scripted, so no key is needed; without this the banner would say that the assistant cannot answer.
webapp.has_api_key = lambda: True

SYNTHETIC = "**Synthetic data: every figure here is invented.** "
CASES = {
    "confirmed malaria": (
        [[("get_weekly_curve", {"disease": "Paludisme confirmé", "years": "2021-2024"})],
         [("publish_result", {"result_id": "R1", "chart": "line", "x": "week", "y": "cases", "series": "year",
                              "title": "Confirmed malaria by week, 2021 to 2024"})]],
        SYNTHETIC + "Cases peak around week 38 each year. To compare 2024 with a full year, cut both to week 43, "
        "where 2024 stops. These are notified cases, not true incidence."),
    "meningitis": (
        [[("rank_places", {"disease": "Méningite", "year": 2022})],
         [("publish_result", {"result_id": "R1", "chart": "bar", "x": "place", "y": "incidence_per_100k",
                              "title": "Meningitis notified per 100,000 inhabitants by region, 2022"})]],
        SYNTHETIC + "In 2022, Zinder notified 89.58 meningitis cases per 100,000 inhabitants, far above Maradi (18.27) "
        "and the national 22.66. The death totals include masked district-weeks, so the table gives them as ranges."),
}


class Router(MdoAgent):
    def __init__(self):
        super().__init__(client=ScriptedClient([]))

    def ask(self, question, on_event=None):
        key = next(k for k in CASES if k in question)
        self.client.script, self.client.answer = CASES[key]
        return super().ask(question, on_event)


def launch(p):
    for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
        try:
            return p.chromium.launch(headless=True, **kw)
        except Exception:  # this browser is not installed
            continue
    raise SystemExit("No Chrome, Edge or Chromium for Playwright.")


def shoot(page, path):
    turn = page.locator(".turn").last
    turn.locator("table.data").first.wait_for(timeout=15000)
    if turn.locator(".chart").count():
        turn.locator(".chart svg").first.wait_for(timeout=15000)
    page.wait_for_timeout(600)
    turn.evaluate("e => e.scrollIntoView()")
    # A long answer pushes its chart below the fold: scroll just enough to show the whole chart.
    chart, ask = turn.locator(".chart").first, page.locator("#question").bounding_box()
    box = chart.bounding_box() if turn.locator(".chart").count() else None
    if box and box["y"] + box["height"] > ask["y"] - 24:
        page.mouse.move(ask["x"] + ask["width"] / 2, ask["y"] - 200)
        page.mouse.wheel(0, box["y"] + box["height"] - ask["y"] + 48)
        page.wait_for_timeout(400)
    page.mouse.move(0, 0)
    page.screenshot(path=path)


def main():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    acc = add(webapp.open_accounts(ROOT / "state"), email="demo@example.org", name="Demo User")
    server = uvicorn.Server(uvicorn.Config(webapp.create_app(acc, Router, ROOT / "state"), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    out = REPO / "docs" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as p:
            browser = launch(p)
            page = browser.new_context(viewport={"width": 1320, "height": 900}, device_scale_factor=2).new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.wait_for_selector("#lock:not([hidden])")
            page.fill("#email", "demo@example.org")
            page.fill("#password", PASSWORD)
            page.click("#lock button[type=submit]")
            page.locator("#examples .example").first.wait_for()
            page.mouse.move(0, 0)
            page.screenshot(path=out / "home.png")
            page.locator(".welcome-links [data-open=example]").click()
            shoot(page, out / "example.png")
            for name, question in [("weekly-curves", "How does confirmed malaria look week by week, 2021 to 2024?"),
                                   ("region-ranking", "Which regions had the highest meningitis rate in 2022?")]:
                page.click("#new-chat")
                page.fill("#question", question)
                page.press("#question", "Enter")
                shoot(page, out / f"{name}.png")
            browser.close()
    finally:
        server.should_exit = True
        time.sleep(0.3)
        shutil.rmtree(ROOT, ignore_errors=True)
    print(f"Screenshots written to {out}")


if __name__ == "__main__":
    main()
