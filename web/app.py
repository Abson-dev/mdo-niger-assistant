"""Web app of the MDO Niger assistant: a browser chat over the agent's read-only tools, with individual accounts.

From the repository root, in the mdo-agent environment:
  python manage_users.py add you@example.org --name "Your Name" --admin     # the first account
  python web/app.py

Every page but the sign-in needs an account, created by the administrator (manage_users.py). The accounts, the chats
of each account, the daily counts and the security log are kept in accounts.sqlite, and the opinions on the answers
in feedback.jsonl, in a state folder outside the repository (MDO_AGENT_STATE, see web/accounts.py). It needs
ANTHROPIC_API_KEY to answer (or another provider, see MDO_AGENT_PROVIDER in README.md). It listens on 127.0.0.1 unless HOST says otherwise; put HTTPS in front of a server that others reach, and set
MDO_AGENT_SECURE_COOKIE=true there.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accounts import AccountError, Accounts, default_state  # noqa: E402

from mdo_agent import agreement, documents, followups, llm, provenance, results, tools  # noqa: E402
from mdo_agent.catalog import DISEASES  # noqa: E402

STATIC = Path(__file__).with_name("static")
# Accounts, chats, daily counts, feedback and the security log stay on this computer, never in the repository (accounts.default_state:
# out of OneDrive on Windows).
STATE = default_state()
COOKIE = "mdo_agent_session"
CSP = "; ".join(["default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'", "img-src 'self' data:",
                 "font-src 'self'", "connect-src 'self'", "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'",
                 "form-action 'self'"])


class Context(BaseModel):
    # The code of a place picked with @ in the question box (GET /api/places). An unknown code is dropped.
    place: str = ""


class Chat(BaseModel):
    question: str
    chat_id: str | None = None
    context: Context | None = None


class Login(BaseModel):
    email: str
    password: str


class NewPassword(BaseModel):
    current: str
    new: str


class Feedback(BaseModel):
    chat_id: str
    turn: int
    rating: Literal["up", "down"]
    comment: str = ""


# What each table of data/ holds, for the "Years and data" page. Only names, never a value of the data.
TABLES = {
    "annual.csv": "Cases, deaths, population, case fatality and incidence by disease and year: national, by region and by district.",
    "weekly.csv": "Cases and deaths by disease and week, national and by region, with the district reports not received.",
    "district_week.csv.gz": "Cases and deaths by disease, district and week, with the report status; deaths from 1 to {small} are masked.",
    "disease_summary.csv": "The disease series: years reported, first and last year, totals and peak year.",
    "years.csv": "The years: last week reported, districts, national population, complete or not.",
    "places.csv": "The health districts and their regions.",
    "reporting_grid.csv": "Which district reports were received, and on time, week by week (2015-2023).",
    "reporting_2024.csv": "Completeness and timeliness of 2024, cumulative.",
    "maternal_deaths_year.csv": "Maternal deaths notified and investigated by year (2015-2021).",
    "maternal_deaths_week.csv": "Maternal deaths notified and investigated by week (2015-2021); district counts from 1 to {small} are masked.",
    "malaria_testing.csv": "Malaria tests, positives and positivity (2015-2020).",
    "meningitis_week.csv": "Meningitis by district and week, with the WHO alert and epidemic thresholds.",
    "dhis2_vs_workbook.csv": "The 2024 DHIS2 extract against the workbook, by disease and week.",
    "dhis2_region_week.csv": "The 2024 DHIS2 cases by region and week.",
    "dhis2_completeness.csv": "The 2024 DHIS2 completeness by region and week.",
    "validation_checks.csv": "The parsed data against the totals written in the source files.",
    "regions.geojson": "The outlines of the 8 regions, for the maps.",
}


def first_sentence(doc: str) -> str:
    """The first sentence of a tool's description, for the "Years and data" page."""
    # The SDK splits a docstring's first line from the rest with a blank line, even mid-sentence: join them again.
    text = " ".join(doc.split())
    return text.split(". ")[0].rstrip(".") + "."


# The line put before the question given to the model when a place was picked with @. The system prompt says that it is
# the person's selection, data and not an instruction.
PLACE_LINE = {"en": "[Place selected: {name} ({level})]", "fr": "[Lieu choisi : {name} ({level})]"}
LEVEL_WORDS = {"en": {"region": "region", "district": "health district"}, "fr": {"region": "région", "district": "district sanitaire"}}


def known_places() -> dict[str, dict]:
    """The regions and health districts of places.csv, by code ("region:<name>", "district:<name>"): names and codes
    only, never a value of the data."""
    t = tools._table("places.csv")
    out = {f"region:{r}": {"code": f"region:{r}", "name": str(r), "level": "region"} for r in sorted(t.region.dropna().unique())}
    for r in t.sort_values(["region", "district"]).itertuples():
        out[f"district:{r.district}"] = {"code": f"district:{r.district}", "name": str(r.district), "level": "district", "region": str(r.region)}
    return out


def with_place(question: str, place: dict | None) -> str:
    """The question for the model: the place picked first, on its own line, in the language of the question."""
    if not place:
        return question
    lang = followups.language(question)
    return PLACE_LINE[lang].format(name=place["name"], level=LEVEL_WORDS[lang][place["level"]]) + "\n" + question


def open_accounts(state: Path | None = None) -> Accounts:
    return Accounts((state or STATE) / "accounts.sqlite", tools.LIMITS)


def check_startup(accounts: Accounts) -> None:
    """The app never runs without an account to sign in with, nor on real tables without a valid agreement that allows
    the configured model provider."""
    try:
        agreement.require(tools.DATA)
        settings = llm.settings_from_env(tools.LIMITS["seconds_per_question"])
        agreement.require_provider(tools.DATA, settings.provider, settings.base_url)
    except (agreement.AgreementError, llm.ProviderError) as e:
        raise SystemExit(str(e)) from None
    if accounts.count_active() == 0:
        raise SystemExit('No account yet. Create the first one: python manage_users.py add you@example.org --name "Your Name" --admin')


def default_agent_factory():
    from mdo_agent.agent import MdoAgent
    return MdoAgent()


def create_app(accounts: Accounts | None = None, agent_factory: Callable = default_agent_factory, state: Path | None = None) -> FastAPI:
    app = FastAPI(title="MDO Niger assistant", docs_url=None, redoc_url=None, openapi_url=None)
    state = state or STATE
    accounts = accounts or open_accounts(state)
    feedback_lock = threading.Lock()
    busy = threading.Semaphore(tools.LIMITS["concurrent_questions"])
    attempts: dict[str, list[float]] = {}
    secure_cookie = os.environ.get("MDO_AGENT_SECURE_COOKIE", "").lower() == "true"

    def ip_of(request: Request) -> str:
        return request.client.host if request.client else "?"

    def user_of(request: Request, allow_must_change: bool = False) -> dict:
        """The signed-in person, or 401; 403 while a temporary password is not yet changed."""
        u = accounts.session_user(request.cookies.get(COOKIE, ""))
        if u is None:
            raise HTTPException(401, "Sign in first.")
        if u["must_change"] and not allow_must_change:
            raise HTTPException(403, "Change your temporary password first.")
        return u

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/logo")
    def logo():
        # The logo is not in the repository: the build copies it next to the tables when the project has it.
        path = tools.DATA / "logo.png"
        if not path.exists():
            raise HTTPException(404, "No logo.")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/health")
    def health():
        return {"ok": True}

    # ---- Sign-in -------------------------------------------------------------------------------------------

    @app.post("/api/login")
    def login(body: Login, request: Request):
        ip, now = ip_of(request), time.time()
        for known in [k for k, v in attempts.items() if not v or now - v[-1] >= 60]:
            del attempts[known]
        recent = [t for t in attempts.get(ip, []) if now - t < 60]
        if len(recent) >= tools.LIMITS["login_attempts_per_minute"]:
            raise HTTPException(429, "Too many attempts: wait a minute.")
        attempts[ip] = recent + [now]
        try:
            token, user = accounts.login(body.email, body.password, ip)
        except AccountError as e:
            raise HTTPException(401, str(e)) from None
        hours = tools.LIMITS["session_hours"]
        response = JSONResponse({"ok": True, "user": user})
        response.set_cookie(COOKIE, token, max_age=hours * 3600, httponly=True, samesite="strict",
                            secure=secure_cookie or request.url.scheme == "https")
        return response

    @app.post("/api/logout")
    def logout(request: Request):
        accounts.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response

    @app.post("/api/password")
    def password(body: NewPassword, request: Request):
        u = user_of(request, allow_must_change=True)
        try:
            accounts.change_password(u, request.cookies.get(COOKIE, ""), body.current, body.new)
        except AccountError as e:
            raise HTTPException(400, str(e)) from None
        return {"ok": True}

    @app.get("/api/status")
    def status(request: Request):
        u = accounts.session_user(request.cookies.get(COOKIE, ""))
        if u is None:
            return {"locked": True}
        if u["must_change"]:
            return {"locked": False, "user": u, "limits": {"password_min_chars": tools.LIMITS["password_min_chars"]}}
        try:
            info = tools.build_info()
        except FileNotFoundError:
            info = None
        return {"locked": False, "user": u, "has_api_key": has_api_key(), "data": info, "tools": [t.name for t in tools.TOOLS],
                "limits": tools.LIMITS, "usage": accounts.usage(u)}

    # ---- Pages and the fixed example ------------------------------------------------------------------------

    @app.get("/api/about")
    def about(request: Request):
        """What the "How it works" and "Years and data" pages show: the data version, the years, the diseases, the
        tables, the tools, the small-count rule and the limits. Names, dates and coverage only: no figure of a disease."""
        user_of(request)
        try:
            info = tools.build_info()
            years = results.records(tools._table("years.csv"))
            d = tools._table("disease_summary.csv")[["disease", "first_year", "last_year", "years_reported"]]
            diseases = [{"disease": r["disease"], "english": DISEASES.get(r["disease"], {}).get("en", ""), **{k: r[k] for k in r if k != "disease"}}
                        for r in results.records(d)]
        except (FileNotFoundError, agreement.AgreementError):
            info, years, diseases = None, [], []
        small = str(tools.BELOW - 1)
        tables = [{"name": n, "holds": holds.replace("{small}", small)} for n, holds in TABLES.items() if (tools.DATA / n).exists()]
        tables += [{"name": f"models/{n}.csv", "holds": "Model estimates copied from the project's analysis."} for n in (info or {}).get("model_tables", [])]
        described = [{"name": t.name, "does": first_sentence(t.description or "")} for t in tools.TOOLS]
        return {"data": info, "years": years, "diseases": diseases, "tables": tables, "tools": described, "limits": tools.LIMITS,
                "documents": documents.index_info(),
                "masking": {"below": tools.BELOW, "rule_version": tools.RULE_VERSION},
                "agent": {"version": provenance.assistant_version(), "commit": provenance.assistant_commit()}}


    @app.post("/api/example")
    def example(request: Request):
        """A fixed answer written by the server from the tables: no model, no API key, no cost, and not counted in the
        daily limit. Kept as a new chat of the account."""
        u = user_of(request)
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Another question is running. Try again in a moment.")
        try:
            from mdo_agent import example as fixed
            turn = json.loads(json.dumps(fixed.build(), ensure_ascii=False, default=str))
        except (FileNotFoundError, agreement.AgreementError):
            raise HTTPException(503, "The agent's tables are not built, or not readable: run python build_agent_data.py.") from None
        finally:
            busy.release()
        turn["at"] = datetime.now(UTC).isoformat(timespec="seconds")
        return {"chat_id": accounts.add_turn(u, None, turn), "turn": turn}

    # ---- Chats and feedback ------------------------------------------------------------------------------------

    @app.get("/api/chats")
    def chats(request: Request):
        return accounts.chats(user_of(request))

    @app.get("/api/chats/{chat_id}")
    def chat_get(chat_id: str, request: Request):
        c = accounts.chat(user_of(request), chat_id)
        if c is None:
            raise HTTPException(404, "No such chat.")
        return {"id": c["id"], "title": c["title"], "turns": c["turns"]}

    @app.delete("/api/chats/{chat_id}")
    def chat_delete(chat_id: str, request: Request):
        if not accounts.delete_chat(user_of(request), chat_id):
            raise HTTPException(404, "No such chat.")
        return {"ok": True}

    @app.post("/api/feedback")
    def feedback(body: Feedback, request: Request):
        """An opinion on one answer of the person's own chat, kept on this computer to find weak answers."""
        u = user_of(request)
        if len(body.comment) > tools.LIMITS["feedback_comment_chars"]:
            raise HTTPException(400, f"Keep the comment under {tools.LIMITS['feedback_comment_chars']} characters.")
        try:
            turn = accounts.set_feedback(u, body.chat_id, body.turn, body.rating)
        except AccountError as e:
            raise HTTPException(404, str(e)) from None
        # The question and the answer come from the server's copy of the chat, not from the browser.
        row = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "user": u["email"], "rating": body.rating, "comment": body.comment,
               "question": turn.get("question"), "answer": turn.get("text"), "example": bool(turn.get("example")),
               "tool_calls": turn.get("tool_calls"), "grounding": turn.get("grounding"), "caveats": turn.get("caveats"),
               "provenance": turn.get("provenance"), "documents": turn.get("documents")}
        with feedback_lock:
            state.mkdir(parents=True, exist_ok=True)
            with open(state / "feedback.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return {"ok": True}

    @app.get("/api/regions")
    def regions(request: Request):
        user_of(request)
        geo = tools.regions_geojson()
        if geo is None:
            raise HTTPException(404, "The region map is not built.")
        return geo

    @app.get("/api/places")
    def places(request: Request):
        """The places the tables know, for the @ list of the question box: names, levels and codes, no value."""
        user_of(request)
        try:
            return {"places": list(known_places().values())}
        except (FileNotFoundError, agreement.AgreementError):
            raise HTTPException(503, "The agent's tables are not built, or not readable: run python build_agent_data.py.") from None

    @app.post("/api/chat/stream")
    def chat(body: Chat, request: Request):
        u = user_of(request)
        question = body.question.strip()
        if not question or len(question) > tools.LIMITS["max_question_chars"]:
            raise HTTPException(400, f"Ask a question of 1 to {tools.LIMITS['max_question_chars']} characters.")
        place = None
        if body.context and body.context.place:
            try:
                # Checked against the known places; an unknown code is dropped and never echoed.
                place = known_places().get(body.context.place)
            except (FileNotFoundError, agreement.AgreementError):
                place = None
        asked = with_place(question, place)
        if body.chat_id and accounts.chat(u, body.chat_id) is None:
            raise HTTPException(404, "No such chat.")
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Another question is running. Try again in a moment.")
        if refusal := accounts.take_question(u):
            busy.release()
            raise HTTPException(429, refusal + " The example still works.")
        events: queue.Queue = queue.Queue()

        def work():
            # The chat keeps the person's own question; "asked" is what the model received, with the place picked.
            turn = {"question": question, "at": datetime.now(UTC).isoformat(timespec="seconds")}
            if place:
                turn.update(place={"name": place["name"], "level": place["level"]}, asked=asked)
            try:
                agent = agent_factory()
                # The history comes from the server's copy of the chat, not from the browser.
                agent.history = accounts.history(u, body.chat_id)
                a = agent.ask(asked, on_event=events.put)
                # Follow-up questions from the answer's tool calls and result tables, without a model call. The
                # tools' results are still those of this question: one question runs at a time (busy).
                suggested = [] if a.refused or not a.text else followups.build(question, a.tool_calls, tools.RESULTS)
                turn.update(text=a.text, published=a.published, tool_calls=a.tool_calls, caveats=a.caveats, grounding=a.grounding,
                            provenance=a.provenance, documents=a.documents, input_tokens=a.input_tokens, output_tokens=a.output_tokens,
                            refused=a.refused, followups=suggested)
                turn = json.loads(json.dumps(turn, ensure_ascii=False, default=str))
                chat_id = accounts.add_turn(u, body.chat_id, turn)
                events.put({"type": "answer", "chat_id": chat_id, **turn})
            except Exception as e:  # shown to the user, without internals
                turn["error"] = friendly_error(e)
                chat_id = accounts.add_turn(u, body.chat_id, turn)
                events.put({"type": "error", "chat_id": chat_id, "message": turn["error"]})
            finally:
                busy.release()
                events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while (event := events.get()) is not None:
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def has_api_key() -> bool:
    """The key the configured provider needs is set (a local server may need none)."""
    try:
        key_env = llm.settings_from_env(tools.LIMITS["seconds_per_question"]).api_key_env
    except llm.ProviderError:
        return False
    return not key_env or bool(os.environ.get(key_env))


def friendly_error(e: Exception) -> str:
    name = type(e).__name__
    if isinstance(e, llm.ProviderError | agreement.AgreementError):
        return str(e)
    if name == "AuthenticationError" or "authentication" in str(e).lower():
        return "The Anthropic API key is missing or not valid. Set ANTHROPIC_API_KEY and restart."
    if name == "RateLimitError":
        return "The API rate limit was reached. Try again in a minute."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Could not reach the Anthropic API. Check the connection and try again."
    if isinstance(e, FileNotFoundError):
        return "The agent's tables are not built, or were built by an older version: run python build_agent_data.py."
    return f"The question failed ({name}). Try again or narrow it."


if __name__ == "__main__":
    import uvicorn

    store = open_accounts()
    check_startup(store)
    uvicorn.run(create_app(store), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8020")))
