"""The MCP server: the same tools as the shell, the cautions and provenance in each result, and real data refused
without the agreement and a declared client provider. In process, on the invented tables."""
import re

import anyio
from mcp import Client

import mcp_server
from mdo_agent import agreement, tools


def session(work):
    async def go():
        async with Client(mcp_server.build_server()) as client:
            return await work(client)

    return anyio.run(go)


def test_lists_the_shell_tools_read_only():
    listed = session(lambda c: c.list_tools()).tools
    names = {t.name for t in listed}
    assert names == {t.name for t in tools.TOOLS} - {"publish_result"} | {"check_answer"}
    for t in listed:
        assert t.input_schema["type"] == "object"
        assert t.annotations.read_only_hint and not t.annotations.destructive_hint


def test_result_carries_cautions_and_provenance():
    r = session(lambda c: c.call_tool("rank_places", {"disease": "meningitis", "year": "2022", "level": "district", "top": "5"}))
    text = r.content[0].text
    assert not r.is_error, text
    assert text.startswith("result_id:")
    assert "# caution:" in text
    assert "# Provenance: Data: demo tables (synthetic)" in text


def test_bad_arguments_and_unknown_tool_are_errors_the_model_can_read():
    r = session(lambda c: c.call_tool("rank_places", {"nope": "1"}))
    assert r.is_error and "disease" in r.content[0].text
    r = session(lambda c: c.call_tool("publish_result", {}))
    assert r.is_error and "Unknown tool" in r.content[0].text


def test_rules_prompt():
    got = session(lambda c: c.get_prompt("mdo_rules"))
    assert "publish_result" in got.messages[0].content.text


def test_real_data_need_agreement_and_declared_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(agreement, "is_synthetic", lambda data: False)
    monkeypatch.setenv(agreement.ENV, str(tmp_path / "none.json"))
    r = session(lambda c: c.call_tool("list_years", {}))
    assert r.is_error and "Refused" in r.content[0].text

    monkeypatch.setattr(agreement, "check_agreement", lambda: {"allowed_model_providers": ["local"]})
    monkeypatch.delenv(mcp_server.CLIENT_ENV, raising=False)
    assert mcp_server.CLIENT_ENV in mcp_server.client_refusal()
    monkeypatch.setenv(mcp_server.CLIENT_ENV, "anthropic")
    assert "does not allow the provider anthropic" in mcp_server.client_refusal()
    monkeypatch.setenv(mcp_server.CLIENT_ENV, "local")
    assert mcp_server.client_refusal() == ""


def test_check_answer_verifies_a_figure_of_a_tool_result_and_flags_an_invented_one():
    async def work(client):
        r = await client.call_tool("rank_places", {"disease": "meningitis", "year": "2022"})
        cases = int(re.search(r"# national 2022: cases=(\d+)", r.content[0].text).group(1))
        draft = f"Niger notified {cases:,} meningitis cases in 2022, against 987,654 in 2021, and 4,321 according to the question."
        return cases, await client.call_tool("check_answer", {"text": draft, "question": "Was it 4,321?"})

    _, r = session(work)
    text = r.content[0].text
    assert not r.is_error, text
    assert "Verified: 1 of 3 figures checked were found in the tool results." in text
    assert "Not found in the tool results, take them from a tool or remove them: 987,654." in text
    assert "Found only in the question, not checked: the question is not a source: 4,321." in text
    assert "fix the points above" in text and '"unverified": ["987,654"]' in text


def test_check_answer_flags_a_direction_against_the_figures_and_says_when_nothing_was_called():
    async def work(client):
        empty = await client.call_tool("check_answer", {"text": "Cases were 1,234."})
        r = await client.call_tool("get_disease_trend", {"disease": "Rougeole", "years": "2021-2022"})
        rows = [line.split(",") for line in r.content[0].text.splitlines() if line.startswith("Rougeole,")]
        x, y = int(rows[0][3]), int(rows[1][3])
        word = "fell" if y > x else "rose"
        return empty, await client.call_tool("check_answer", {"text": f"Measles cases {word} from {x:,} in 2021 to {y:,} in 2022."})

    empty, r = session(work)
    assert "No tool result yet in this session" in empty.content[0].text and "Not found" in empty.content[0].text
    assert "Direction does not match the figures" in r.content[0].text


def test_the_store_of_tool_results_is_bounded_and_keeps_data_and_documents_apart():
    recent = mcp_server.Recent(size=2)
    for i in range(3):
        tools.begin_question()
        tools.OUTPUTS.append(f"data {i}")
        tools.DOC_OUTPUTS.append(f"document {i}")
        recent.keep()
    assert list(recent.data) == ["data 1", "data 2"] and list(recent.documents) == ["document 1", "document 2"]
    assert mcp_server.RECENT_OUTPUTS == 40
    assert "check_answer" in mcp_server.INSTRUCTIONS
