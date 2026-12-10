"""Week 3 tests: FastAPI service, progress streaming, search retries.

Everything runs offline: the API tests use demo mode or injected
runners, and the retry tests use fake search tools / mocked HTTP.
"""

from __future__ import annotations

import json

import pytest
import requests
from fastapi.testclient import TestClient

from deep_research_agent.agents import AgentError, research_sub_question
from deep_research_agent.api import create_app
from deep_research_agent.demo_llm import DemoChatModel
from deep_research_agent.graph import iter_research, run_research
from deep_research_agent.search import (
    DuckDuckGoSearchTool,
    RetryingSearchTool,
    SearchError,
    get_search_tool,
)

SAMPLE_QUESTION = "How do multi-agent systems coordinate work with LangGraph?"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


# ---------------------------------------------------------------------------
# Progress reporting in the pipeline
# ---------------------------------------------------------------------------

def test_iter_research_yields_progress_in_pipeline_order():
    events = list(iter_research(SAMPLE_QUESTION, demo=True))
    stages = [event["stage"] for event in events]
    assert stages[0] == "started"
    assert stages[1] == "planner"
    assert stages.count("researcher") == 3  # one per sub-question
    assert stages[-3:] == ["fact-checker", "writer", "done"]
    assert all(event["detail"] for event in events)


def test_iter_research_done_event_carries_full_result():
    events = list(iter_research(SAMPLE_QUESTION, demo=True))
    result = events[-1]["result"]
    assert result["demo"] is True
    assert result["report"].startswith("# Research Report — ")
    assert result["sources"]
    # Progress inside the result matches the streamed agent events.
    assert [e["stage"] for e in result["progress"]] == [
        e["stage"] for e in events[1:-1]
    ]


def test_run_research_includes_progress():
    result = run_research(SAMPLE_QUESTION, demo=True)
    stages = [event["stage"] for event in result["progress"]]
    assert stages[0] == "planner"
    assert stages[-1] == "writer"


def test_iter_research_rejects_empty_question():
    with pytest.raises(ValueError):
        list(iter_research("   ", demo=True))


# ---------------------------------------------------------------------------
# Search retries and error handling
# ---------------------------------------------------------------------------

class FlakyTool:
    """Fails ``failures`` times with a retryable error, then succeeds."""

    def __init__(self, failures: int, retryable: bool = True) -> None:
        self.failures = failures
        self.retryable = retryable
        self.calls = 0

    def search(self, query, max_results=5):
        self.calls += 1
        if self.calls <= self.failures:
            raise SearchError("transient boom", retryable=self.retryable)
        return [{"title": "T", "url": "https://example.com", "snippet": "S"}]


def test_retrying_tool_recovers_from_transient_failures():
    delays: list[float] = []
    tool = RetryingSearchTool(FlakyTool(failures=2), max_retries=3,
                              backoff_seconds=0.5, sleep=delays.append)
    hits = tool.search("langgraph")
    assert hits and hits[0]["url"] == "https://example.com"
    assert delays == [0.5, 1.0]  # exponential backoff


def test_retrying_tool_gives_up_after_max_retries():
    inner = FlakyTool(failures=99)
    tool = RetryingSearchTool(inner, max_retries=2,
                              backoff_seconds=0.01, sleep=lambda _: None)
    with pytest.raises(SearchError, match="after 3 attempts"):
        tool.search("langgraph")
    assert inner.calls == 3


def test_retrying_tool_does_not_retry_permanent_failures():
    inner = FlakyTool(failures=99, retryable=False)
    tool = RetryingSearchTool(inner, max_retries=3, sleep=lambda _: None)
    with pytest.raises(SearchError):
        tool.search("langgraph")
    assert inner.calls == 1


def test_retrying_tool_caps_backoff():
    delays: list[float] = []
    tool = RetryingSearchTool(FlakyTool(failures=99), max_retries=4,
                              backoff_seconds=4.0, max_backoff_seconds=8.0,
                              sleep=delays.append)
    with pytest.raises(SearchError):
        tool.search("langgraph")
    assert delays == [4.0, 8.0, 8.0, 8.0]


class FakeResponse:
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text


@pytest.mark.parametrize("status,retryable", [(429, True), (503, True),
                                              (403, False), (404, False)])
def test_duckduckgo_http_status_retryable_flag(monkeypatch, status, retryable):
    monkeypatch.setattr(
        "deep_research_agent.search.requests.post",
        lambda *a, **k: FakeResponse(status))
    with pytest.raises(SearchError) as excinfo:
        DuckDuckGoSearchTool().search("langgraph")
    assert excinfo.value.retryable is retryable


def test_duckduckgo_timeout_is_retryable(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.Timeout("too slow")

    monkeypatch.setattr("deep_research_agent.search.requests.post", boom)
    with pytest.raises(SearchError) as excinfo:
        DuckDuckGoSearchTool().search("langgraph")
    assert excinfo.value.retryable is True


def test_live_search_tool_is_wrapped_with_retries():
    assert isinstance(get_search_tool(demo=False), RetryingSearchTool)


def test_researcher_degrades_when_search_keeps_failing():
    class DeadTool:
        def search(self, query, max_results=5):
            raise SearchError("search is down (after 4 attempts)")

    finding = research_sub_question(
        DemoChatModel(), DeadTool(), "What is LangGraph?")
    assert finding["sources"] == []
    assert finding["notes"] == []
    assert "search is down" in finding["error"]


# ---------------------------------------------------------------------------
# FastAPI service
# ---------------------------------------------------------------------------

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["demo_available"] is True


def test_index_lists_endpoints(client):
    body = client.get("/").json()
    assert "POST /research" in body["endpoints"]
    assert "POST /research/stream" in body["endpoints"]


def test_research_endpoint_demo_mode(client):
    response = client.post(
        "/research", json={"question": SAMPLE_QUESTION, "demo": True})
    assert response.status_code == 200
    body = response.json()
    assert body["demo"] is True
    assert body["question"] == SAMPLE_QUESTION
    assert len(body["sub_questions"]) == 3
    assert body["sources"]
    assert all({"title", "url", "snippet"} <= set(s) for s in body["sources"])
    assert body["report"].startswith("# Research Report — ")
    assert "## Sources" in body["report"]
    stages = [event["stage"] for event in body["progress"]]
    assert stages[0] == "planner" and stages[-1] == "writer"


def test_research_endpoint_respects_max_results(client):
    response = client.post(
        "/research",
        json={"question": SAMPLE_QUESTION, "demo": True, "max_results": 1})
    assert response.status_code == 200
    assert response.json()["sources"]


@pytest.mark.parametrize("payload", [
    {"question": "", "demo": True},
    {"question": "   ", "demo": True},
    {"question": "hi", "demo": True},
    {"demo": True},  # question missing
    {"question": SAMPLE_QUESTION, "max_results": 0},
    {"question": SAMPLE_QUESTION, "max_results": 11},
])
def test_research_endpoint_validation(client, payload):
    assert client.post("/research", json=payload).status_code == 422


def test_research_stream_emits_progress_then_result(client):
    with client.stream(
            "POST", "/research/stream",
            json={"question": SAMPLE_QUESTION, "demo": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "application/x-ndjson")
        events = [json.loads(line) for line in response.iter_lines() if line]
    stages = [event["stage"] for event in events]
    assert stages[0] == "started"
    assert stages.count("researcher") == 3
    assert stages[-1] == "done"
    assert events[-1]["result"]["report"].startswith("# Research Report — ")


def test_research_endpoint_maps_search_failure_to_502():
    def failing_runner(question, demo=False, max_results=5):
        raise SearchError("web search failed (after 4 attempts)")

    failing_client = TestClient(create_app(runner=failing_runner))
    response = failing_client.post(
        "/research", json={"question": SAMPLE_QUESTION})
    assert response.status_code == 502
    assert "web search failed" in response.json()["detail"]


def test_research_endpoint_maps_agent_failure_to_502():
    def failing_runner(question, demo=False, max_results=5):
        raise AgentError("planner returned no sub-questions")

    failing_client = TestClient(create_app(runner=failing_runner))
    response = failing_client.post(
        "/research", json={"question": SAMPLE_QUESTION})
    assert response.status_code == 502


def test_research_stream_reports_mid_stream_failure_as_error_event():
    def failing_streamer(question, demo=False, max_results=5):
        yield {"stage": "started", "status": "running", "detail": "go"}
        raise SearchError("web search failed")

    failing_client = TestClient(create_app(streamer=failing_streamer))
    response = failing_client.post(
        "/research/stream", json={"question": SAMPLE_QUESTION})
    assert response.status_code == 200  # streaming already started
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert events[0]["stage"] == "started"
    assert events[-1]["stage"] == "error"
    assert "web search failed" in events[-1]["detail"]
