"""End-to-end tests for the research pipeline in demo mode.

Everything here runs offline with no API key: the demo model answers the
agent prompts with rule-based JSON, and the demo search tool answers from
a canned corpus, so the tests can assert on the exact outline produced
for the example question.
"""

from pathlib import Path

import pytest

from deep_research_agent.agents import (
    AgentError,
    plan_sub_questions,
    research_sub_question,
)
from deep_research_agent.demo_llm import DemoChatModel
from deep_research_agent.graph import render_outline, run_research
from deep_research_agent.search import (
    DemoSearchTool,
    DuckDuckGoSearchTool,
    SearchError,
)

SAMPLE_QUESTION = (
    Path(__file__).parent.parent / "examples" / "sample_question.txt"
).read_text(encoding="utf-8").strip()


@pytest.fixture(scope="module")
def result() -> dict:
    return run_research(SAMPLE_QUESTION, demo=True)


@pytest.fixture(scope="module")
def findings(result) -> list[dict]:
    return result["findings"]


def test_demo_mode_is_flagged(result):
    assert result["demo"] is True


def test_planner_returns_three_sub_questions(result):
    sub_questions = result["sub_questions"]
    assert len(sub_questions) == 3
    assert all(SAMPLE_QUESTION in sq for sq in sub_questions)
    assert sub_questions[0].startswith("Background")
    assert sub_questions[1].startswith("Current approaches")
    assert sub_questions[2].startswith("Trade-offs")


def test_planner_rejects_empty_question():
    with pytest.raises(ValueError):
        plan_sub_questions(DemoChatModel(), "   ")


def test_each_sub_question_has_sources_and_notes(findings):
    assert len(findings) == 3
    for finding in findings:
        assert finding["sources"], f"no sources for {finding['sub_question']}"
        assert finding["notes"], f"no notes for {finding['sub_question']}"
        for note in finding["notes"]:
            assert 1 <= note["citation"] <= len(finding["sources"])


def test_langgraph_sources_are_cited(findings):
    urls = [s["url"] for f in findings for s in f["sources"]]
    assert any("langgraph" in url for url in urls), \
        "expected a LangGraph source for the example question"


def test_outline_contains_question_sections_and_sources(result):
    outline = result["outline"]
    assert SAMPLE_QUESTION in outline
    for sub_question in result["sub_questions"]:
        assert sub_question in outline
    assert "langchain-ai.github.io/langgraph" in outline
    assert "## Sources" in outline


def test_render_outline_marks_unanswered_sub_questions():
    outline = render_outline(
        "A question nobody can answer",
        ["Sub-question one"],
        [{"sub_question": "Sub-question one", "sources": [], "notes": []}],
    )
    assert "No sources found" in outline


def test_demo_search_ranks_by_keyword_overlap():
    tool = DemoSearchTool()
    hits = tool.search("How do multi-agent systems coordinate with LangGraph?")
    assert hits, "demo search found nothing for the example question"
    assert "langgraph" in (hits[0]["title"] + hits[0]["url"]).lower()
    assert len(hits) <= 5


def test_demo_search_returns_nothing_for_unrelated_query():
    hits = DemoSearchTool().search("best sourdough starter hydration ratio")
    assert hits == []


def test_researcher_reports_no_sources_honestly():
    finding = research_sub_question(
        DemoChatModel(), DemoSearchTool(),
        "best sourdough starter hydration ratio")
    assert finding["sources"] == []
    assert finding["notes"] == []


def test_agent_rejects_non_json_model_reply():
    from langchain_core.messages import AIMessage

    class BadModel(DemoChatModel):
        def _generate(self, *args, **kwargs):
            from langchain_core.outputs import ChatGeneration, ChatResult
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="nope"))])

    with pytest.raises(AgentError):
        plan_sub_questions(BadModel(), "What is RAG?")


_DDG_HTML = """
<html><body>
<div class="result">
  <a class="result__a" href="https://example.com/langgraph">LangGraph docs</a>
  <a class="result__snippet" href="#">Graphs for multi-agent systems.</a>
</div>
<div class="result">
  <a class="result__a" href="https://example.com/rag">RAG paper</a>
  <a class="result__snippet" href="#">Retrieval-augmented generation.</a>
</div>
</body></html>
"""


def test_duckduckgo_tool_parses_results(monkeypatch):
    class FakeResponse:
        text = _DDG_HTML

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "deep_research_agent.search.requests.post",
        lambda *args, **kwargs: FakeResponse())
    results = DuckDuckGoSearchTool().search("langgraph multi-agent")
    assert len(results) == 2
    assert results[0]["title"] == "LangGraph docs"
    assert results[0]["url"] == "https://example.com/langgraph"
    assert results[0]["snippet"] == "Graphs for multi-agent systems."


def test_duckduckgo_tool_raises_search_error_on_failure(monkeypatch):
    import requests

    def boom(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(
        "deep_research_agent.search.requests.post", boom)
    with pytest.raises(SearchError):
        DuckDuckGoSearchTool().search("langgraph")


def test_cli_prints_outline(capsys):
    from deep_research_agent.cli import main

    assert main([SAMPLE_QUESTION, "--demo"]) == 0
    captured = capsys.readouterr()
    assert SAMPLE_QUESTION in captured.out
    assert "## Sources" in captured.out


def test_cli_json_output(capsys):
    import json

    from deep_research_agent.cli import main

    assert main([SAMPLE_QUESTION, "--demo", "--json"]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["demo"] is True
    assert len(parsed["findings"]) == 3


def test_cli_rejects_empty_question():
    from deep_research_agent.cli import main

    assert main(["", "--demo"]) == 1


def test_run_research_rejects_empty_question():
    with pytest.raises(ValueError):
        run_research("  ")
