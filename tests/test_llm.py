"""The model provider layer: configuration, the OpenAI-compatible path against a fake HTTP server (tool call round
trip, malformed tool call, timeout, errors), the explicit tool loop with any provider, and the agreement's check of
the provider when real tables are used. No network, no model."""
import hashlib
import json

import app as webapp
import httpx
import pytest
from webutil import store

from mdo_agent import agreement, llm, tools
from mdo_agent.agent import SYSTEM, MdoAgent

LOCAL = "http://127.0.0.1:11434/v1"


def settings(**change):
    env = {"MDO_AGENT_PROVIDER": "openai_compatible", "MDO_AGENT_MODEL": "local-model", "MDO_AGENT_BASE_URL": LOCAL} | change
    return llm.settings_from_env(180, env)


# ---- Configuration ------------------------------------------------------------------------------------------------

def test_the_default_is_anthropic_as_before():
    s = llm.settings_from_env(180, {})
    assert (s.provider, s.model, s.base_url, s.api_key_env, s.timeout, s.effort) == ("anthropic", "claude-opus-5-5", "", "ANTHROPIC_API_KEY", 180, "high")
    assert isinstance(llm.make(s, client=object()), llm.AnthropicProvider)


@pytest.mark.parametrize(("env", "why"), [
    ({"MDO_AGENT_PROVIDER": "other"}, "must be anthropic or openai_compatible"),
    ({"MDO_AGENT_PROVIDER": "openai_compatible", "MDO_AGENT_BASE_URL": LOCAL}, "MDO_AGENT_MODEL"),
    ({"MDO_AGENT_PROVIDER": "openai_compatible", "MDO_AGENT_MODEL": "m"}, "MDO_AGENT_BASE_URL"),
    ({"MDO_AGENT_TIMEOUT": "soon"}, "number of seconds"),
])
def test_a_wrong_configuration_says_what_to_set(env, why):
    with pytest.raises(llm.ProviderError, match=why):
        llm.settings_from_env(180, env)


def test_an_openai_compatible_provider_is_configured_by_environment():
    s = settings(MDO_AGENT_TIMEOUT="30")
    assert (s.provider, s.model, s.base_url, s.api_key_env, s.timeout) == ("openai_compatible", "local-model", LOCAL, "", 30.0)
    assert llm.host(s.base_url) == "127.0.0.1"


# ---- The OpenAI-compatible path, against a fake server ------------------------------------------------------------

def completion(message, finish, prompt=100, completion_tokens=20, cached=0):
    return {"id": "c1", "object": "chat.completion", "model": "local-model",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "prompt_tokens_details": {"cached_tokens": cached}}}


def tool_call(name, arguments, cid="call_1"):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def fake_server(replies, seen, **env):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)})
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)
    return llm.OpenAICompatibleProvider(settings(**env), http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_a_tool_call_round_trip_through_the_agent():
    seen = []
    provider = fake_server([completion(tool_call("get_disease_trend", json.dumps({"disease": "Rougeole", "years": "2019"})), "tool_calls", cached=40),
                            completion({"content": "Measles in 2019: see the table."}, "stop")], seen)
    a = MdoAgent(provider=provider).ask("Measles in 2019?")

    assert a.text == "Measles in 2019: see the table." and [c["tool"] for c in a.tool_calls] == ["get_disease_trend"]
    assert a.input_tokens == 200 and a.output_tokens == 40 and a.cache_read_tokens == 40
    first, second = seen[0]["body"], seen[1]["body"]
    assert seen[0]["url"] == f"{LOCAL}/chat/completions" and first["model"] == "local-model" and "authorization" not in seen[0]["headers"]
    assert first["messages"][0] == {"role": "system", "content": SYSTEM} and first["messages"][-1] == {"role": "user", "content": "Measles in 2019?"}
    assert {t["function"]["name"] for t in first["tools"]} == {t.name for t in tools.TOOLS} and first["tools"][0]["type"] == "function"
    assistant, result = second["messages"][-2], second["messages"][-1]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert result["role"] == "tool" and result["tool_call_id"] == "call_1" and result["content"].startswith("result_id: R1")
    assert a.published and a.caveats  # the tables and cautions reach the reader whatever the provider


def test_a_malformed_tool_call_goes_back_to_the_model():
    seen = []
    provider = fake_server([completion(tool_call("get_disease_trend", "{disease: measles"), "tool_calls"),
                            completion(tool_call("get_year_overview", json.dumps(["not", "an", "object"]), "call_2"), "tool_calls"),
                            completion(tool_call("no_such_tool", "{}", "call_3"), "tool_calls"),
                            completion({"content": "I could not read the table."}, "stop")], seen)
    a = MdoAgent(provider=provider).ask("Measles?")
    assert a.text == "I could not read the table." and a.tool_calls == []
    errors = [s["body"]["messages"][-1]["content"] for s in seen[1:]]
    assert "not a JSON object" in errors[0] and "not a JSON object" in errors[1] and "Unknown tool 'no_such_tool'" in errors[2]


def test_a_server_that_does_not_answer_in_time():
    provider = fake_server([httpx.ReadTimeout("slow")], [], MDO_AGENT_TIMEOUT="5")
    with pytest.raises(llm.ProviderError, match="did not answer within 5 seconds") as e:
        MdoAgent(provider=provider).ask("q")
    assert "did not answer" in webapp.friendly_error(e.value)


@pytest.mark.parametrize(("reply", "why"), [(httpx.Response(500, text="model not loaded"), "answered 500"),
                                            (httpx.Response(200, json={"oops": 1}), "not a chat completion"),
                                            (httpx.ConnectError("refused"), "Could not reach")])
def test_server_errors_say_what_happened(reply, why):
    with pytest.raises(llm.ProviderError, match=why):
        MdoAgent(provider=fake_server([reply], [])).ask("q")


def test_a_key_is_sent_only_when_configured(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_KEY", "secret-test-value")
    seen = []
    fake_server([completion({"content": "ok"}, "stop")], seen, MDO_AGENT_API_KEY_ENV="LOCAL_MODEL_KEY").complete("s", [], [], 10)
    assert seen[0]["headers"]["authorization"] == "Bearer secret-test-value"
    monkeypatch.delenv("LOCAL_MODEL_KEY")
    with pytest.raises(llm.ProviderError, match="LOCAL_MODEL_KEY is empty"):
        fake_server([], [], MDO_AGENT_API_KEY_ENV="LOCAL_MODEL_KEY")


def test_stop_reasons_are_normalized():
    seen = []
    p = fake_server([completion({"content": "cut"}, "length"), completion({"content": "no"}, "content_filter"),
                     completion(tool_call("list_years", "{}"), "stop")], seen)
    assert [p.complete("s", [], [], 10).stop_reason for _ in range(3)] == ["max_tokens", "refusal", "tool_use"]


# ---- The loop is the same for every provider ----------------------------------------------------------------------

class Scripted:
    """A provider in a few lines: what the agent needs from one."""
    name, model, base_url = "test", "m", ""

    def __init__(self, replies):
        self.replies, self.sent = replies, []

    def complete(self, system, messages, tools_, max_tokens):
        self.sent.append(list(messages))
        return self.replies.pop(0)

    def assistant_turn(self, reply):
        return [{"role": "assistant", "content": reply.text}]

    def tool_results(self, results):
        return [{"role": "tool", "content": out, "error": err} for _, out, err in results]


def test_a_paused_turn_is_sent_back_without_running_tools():
    p = Scripted([llm.Reply("", [], "pause_turn"), llm.Reply("Done.", [], "end_turn")])
    a = MdoAgent(provider=p).ask("q")
    assert a.text == "Done." and p.sent[1][-1] == {"role": "assistant", "content": ""} and a.tool_calls == []


def test_a_cut_answer_and_a_time_out_are_said(monkeypatch):
    assert "cut off" in MdoAgent(provider=Scripted([llm.Reply("Partial", [], "max_tokens")])).ask("q").text
    monkeypatch.setitem(tools.LIMITS, "seconds_per_question", -1)
    p = Scripted([llm.Reply("", [llm.ToolCall("1", "list_years", {})], "tool_use")])
    a = MdoAgent(provider=p).ask("q")
    assert "limit for one question" in a.text and a.tool_calls == [], "the tools of a reply that comes too late do not run"


def test_a_tool_that_fails_returns_an_error_to_the_model():
    p = Scripted([llm.Reply("", [llm.ToolCall("1", "get_disease_trend", {"disease": "Rougeole", "years": 2019})], "tool_use"), llm.Reply("ok", [], "end_turn")])
    MdoAgent(provider=p).ask("q")
    result = p.sent[1][-1]
    assert result["error"] is True and "Invalid arguments" in result["content"]


# ---- The agreement allows the provider -----------------------------------------------------------------------------

def agreement_file(tmp_path, **change):
    copy = tmp_path / "signed.pdf"
    copy.write_bytes(b"signed")
    a = {"reference": "A-1", "data_owner": "Owner", "signed_on": "2026-01-01", "expires_on": "2099-12-31", "scope": "Aggregates",
         "signed_copy_sha256": hashlib.sha256(b"signed").hexdigest(), "covers_sending_aggregates_to_model_provider": True,
         "provider_does_not_train_on_data": True, "authorised_roles": ["analyst"], "exclusions": ""} | change
    path = tmp_path / "agreement.local.json"
    path.write_text(json.dumps(a), encoding="utf-8")
    return a, path


@pytest.mark.parametrize(("allowed", "hosts", "provider", "url", "ok"), [
    (None, [], "anthropic", "", True),  # an agreement written before the list covers the Anthropic API only
    (None, [], "openai_compatible", LOCAL, False),
    (["anthropic"], [], "anthropic", "https://api.anthropic.com", True),
    (["anthropic"], [], "anthropic", "https://proxy.example.org", False),
    (["local"], [], "anthropic", "", False),
    (["local"], [], "openai_compatible", LOCAL, True),
    (["local"], [], "openai_compatible", "http://localhost:8080/v1", True),
    (["local"], [], "openai_compatible", "http://gpu-server.lan:8000/v1", False),
    (["local"], ["gpu-server.lan"], "openai_compatible", "http://gpu-server.lan:8000/v1", True),
    (["anthropic", "local"], [], "openai_compatible", "https://api.example.com/v1", False),
    ("anthropic", [], "anthropic", "", False),
])
def test_the_agreement_names_the_providers_allowed(tmp_path, allowed, hosts, provider, url, ok):
    change = {"local_model_hosts": hosts} | ({} if allowed is None else {"allowed_model_providers": allowed})
    a, _ = agreement_file(tmp_path, **change)
    if ok:
        agreement.check_provider(a, provider, url)
    else:
        with pytest.raises(agreement.AgreementError, match="Refused"):
            agreement.check_provider(a, provider, url)


def test_the_example_lists_the_providers():
    example = json.loads((agreement.REPO / agreement.EXAMPLE).read_text(encoding="utf-8"))
    assert example["allowed_model_providers"] == ["anthropic"] and example["local_model_hosts"] == []


def test_real_tables_refuse_a_provider_the_agreement_does_not_allow(tmp_path, monkeypatch):
    _, path = agreement_file(tmp_path, allowed_model_providers=["anthropic"])
    monkeypatch.setenv(agreement.ENV, str(path))
    data = tmp_path / "data"
    data.mkdir()
    (data / "build_info.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    monkeypatch.setattr(tools, "DATA", data)
    local = fake_server([], [])
    with pytest.raises(agreement.AgreementError, match="local model"):
        MdoAgent(provider=local)
    for key, value in {"MDO_AGENT_PROVIDER": "openai_compatible", "MDO_AGENT_MODEL": "m", "MDO_AGENT_BASE_URL": LOCAL}.items():
        monkeypatch.setenv(key, value)
    accounts = store(tmp_path / "state")
    with pytest.raises(SystemExit, match="local model"):
        webapp.check_startup(accounts)
    with pytest.raises(SystemExit, match="does not name"):  # Anthropic requests sent elsewhere
        monkeypatch.delenv("MDO_AGENT_PROVIDER")
        webapp.check_startup(accounts)
    monkeypatch.delenv("MDO_AGENT_BASE_URL")
    webapp.check_startup(accounts)  # the Anthropic API is allowed
    # Synthetic tables never need an agreement, whatever the provider.
    (data / "build_info.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    agreement.require_provider(data, "openai_compatible", "https://anywhere.example.com/v1")
