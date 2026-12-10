"""Search tool abstraction for the deep research agent.

A search tool answers a query with a ranked list of sources (title, URL,
snippet). The pipeline only ever talks to the ``SearchTool`` protocol, so
the source of results can be swapped without touching the agents:

- :class:`DemoSearchTool` — a small canned corpus scored by keyword
  overlap. Runs offline; this is what demo mode uses.
- :class:`DuckDuckGoSearchTool` — a real web search against DuckDuckGo's
  HTML endpoint. No API key needed.
- :class:`RetryingSearchTool` — wraps a live tool and retries transient
  failures (timeouts, connection errors, HTTP 429/5xx) with exponential
  backoff, so one flaky request does not sink a research run.
"""

from __future__ import annotations

import html as html_lib
import re
import time
from collections.abc import Callable
from typing import Protocol, TypedDict

import requests


class Source(TypedDict):
    """One search hit: a title, a URL, and a short snippet."""

    title: str
    url: str
    snippet: str


class SearchError(RuntimeError):
    """Raised when a live search cannot return results.

    ``retryable`` marks transient failures (timeouts, connection errors,
    HTTP 429/5xx) that :class:`RetryingSearchTool` may retry; permanent
    failures (other HTTP 4xx) are not retried.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class SearchTool(Protocol):
    """Anything that can answer a query with ranked sources."""

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        """Return up to ``max_results`` sources for ``query``."""
        ...


# ---------------------------------------------------------------------------
# Demo corpus
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "how do does did what is are was were why when where which who whom "
    "the a an and or for with of to in on at by from as can could should "
    "would i you we they he she it this that these those there here about "
    "into over under between through after before than then so such more "
    "most other some any no not only own same too very just also".split()
)

_DEMO_CORPUS: list[Source] = [
    {
        "title": "LangGraph: Multi-Agent Workflows",
        "url": "https://langchain-ai.github.io/langgraph/concepts/multi_agent/",
        "snippet": (
            "LangGraph orchestrates multiple agents as nodes in a graph, "
            "with shared state passed between them. Common patterns are "
            "the supervisor, where one agent delegates to specialists, and "
            "the swarm, where agents hand work off to each other directly."
        ),
    },
    {
        "title": "Building effective agents (Anthropic)",
        "url": "https://www.anthropic.com/engineering/building-effective-agents",
        "snippet": (
            "Effective agent systems combine a language model with "
            "orchestration patterns such as orchestrator-workers, where a "
            "lead model splits work across sub-agents that run in parallel, "
            "and evaluator-optimizer loops that refine an answer over "
            "several passes."
        ),
    },
    {
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "url": "https://arxiv.org/abs/2005.11401",
        "snippet": (
            "Retrieval-augmented generation pairs a retriever over an "
            "external knowledge base with a sequence-to-sequence model, so "
            "answers stay grounded in retrieved passages instead of only "
            "in the model's weights."
        ),
    },
    {
        "title": "Hybrid search: combining BM25 and dense retrieval",
        "url": "https://www.elastic.co/blog/hybrid-search",
        "snippet": (
            "Hybrid search merges keyword matching (BM25) with dense vector "
            "similarity, then re-ranks the combined candidates with a "
            "cross-encoder. The keyword side catches exact terms, the "
            "vector side catches meaning, and together they beat either "
            "approach alone."
        ),
    },
    {
        "title": "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena",
        "url": "https://arxiv.org/abs/2306.05685",
        "snippet": (
            "Strong language models can grade other models' answers almost "
            "as reliably as humans on open-ended questions, which makes "
            "LLM-as-a-judge a practical way to score research and writing "
            "agents without labelling a large dataset by hand."
        ),
    },
    {
        "title": "FastAPI: modern, fast web APIs with Python",
        "url": "https://fastapi.tiangolo.com/",
        "snippet": (
            "FastAPI is a Python web framework for building APIs with "
            "automatic request validation, OpenAPI documentation, and "
            "async support, which makes it a natural fit for serving an "
            "agent pipeline behind a single POST endpoint."
        ),
    },
    {
        "title": "LangGraph supervisor and swarm patterns",
        "url": "https://langchain-ai.github.io/langgraph/tutorials/multi_agent/agent_supervisor/",
        "snippet": (
            "In the supervisor pattern a central agent plans the work and "
            "routes each step to the right specialist; in the swarm pattern "
            "agents hand off to each other with no centre. Both patterns "
            "share state through the graph, so every agent sees the same "
            "facts and findings."
        ),
    },
    {
        "title": "Tool calling with LangChain",
        "url": "https://python.langchain.com/docs/concepts/tools/",
        "snippet": (
            "LangChain tools let a language model call out to the world — "
            "web search, databases, APIs — and read the results back into "
            "its reasoning, which is what turns a chat model into an agent "
            "that can gather evidence instead of guessing."
        ),
    },
]


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


class DemoSearchTool:
    """Keyword search over the canned demo corpus.

    Scores each source by how many distinct content words from the query
    appear in its title or snippet, and returns the best matches first.
    Fully deterministic: the same query always returns the same sources
    in the same order.
    """

    def __init__(self, corpus: list[Source] | None = None) -> None:
        self._corpus = list(corpus if corpus is not None else _DEMO_CORPUS)

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        query_words = _content_words(query)
        if not query_words:
            return []
        scored: list[tuple[int, int, Source]] = []
        for idx, source in enumerate(self._corpus):
            haystack = _content_words(
                f"{source['title']} {source['snippet']}")
            score = len(query_words & haystack)
            if score:
                scored.append((score, idx, source))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [source for _, _, source in scored[:max_results]]


# ---------------------------------------------------------------------------
# Live web search (DuckDuckGo HTML endpoint, no key needed)
# ---------------------------------------------------------------------------

_DDG_URL = "https://html.duckduckgo.com/html/"
_DDG_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}
_RESULT_RE = re.compile(
    r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL,
)
_SNIPPET_RE = re.compile(
    r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(text: str) -> str:
    return html_lib.unescape(_TAG_RE.sub("", text)).strip()


class DuckDuckGoSearchTool:
    """Real web search via DuckDuckGo's HTML endpoint.

    No API key is required. A failed request raises :class:`SearchError`
    with the underlying cause attached; wrap it in
    :class:`RetryingSearchTool` (as :func:`get_search_tool` does) to
    retry transient failures with backoff.
    """

    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        try:
            response = requests.post(
                _DDG_URL,
                data={"q": query},
                headers=_DDG_HEADERS,
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            # Timeouts and connection errors are transient by nature.
            raise SearchError(
                f"web search failed for {query!r}: {exc}",
                retryable=True) from exc
        status = getattr(response, "status_code", 200)
        if status == 429 or status >= 500:
            raise SearchError(
                f"web search failed for {query!r}: HTTP {status}",
                retryable=True)
        if status >= 400:
            raise SearchError(
                f"web search failed for {query!r}: HTTP {status}",
                retryable=False)
        return self._parse(response.text, max_results)

    @staticmethod
    def _parse(page_html: str, max_results: int) -> list[Source]:
        titles = _RESULT_RE.findall(page_html)
        snippets = _SNIPPET_RE.findall(page_html)
        results: list[Source] = []
        for idx, (url, raw_title) in enumerate(titles[:max_results]):
            snippet = _clean_html(snippets[idx]) if idx < len(snippets) else ""
            results.append({
                "title": _clean_html(raw_title),
                "url": html_lib.unescape(url),
                "snippet": snippet,
            })
        return results


class RetryingSearchTool:
    """Retry a search tool on transient failures, with exponential backoff.

    Only :class:`SearchError` instances marked ``retryable`` are retried, up to
    ``max_retries`` extra attempts, sleeping ``backoff_seconds * 2**n``
    (capped at ``max_backoff_seconds``) between attempts. ``sleep`` is
    injectable so tests can record delays instead of waiting. When every
    attempt fails, the last error is re-raised with the attempt count.
    """

    def __init__(
        self,
        inner: SearchTool,
        *,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self._inner = inner
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        last_error: SearchError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return self._inner.search(query, max_results=max_results)
            except SearchError as exc:
                last_error = exc
                if not exc.retryable or attempt == self._max_retries:
                    break
                delay = min(
                    self._backoff_seconds * (2 ** attempt),
                    self._max_backoff_seconds,
                )
                if delay > 0:
                    self._sleep(delay)
        assert last_error is not None  # the loop always runs at least once
        if self._max_retries and last_error.retryable:
            raise SearchError(
                f"{last_error} (after {self._max_retries + 1} attempts)",
                retryable=True,
            ) from last_error
        raise last_error


def get_search_tool(demo: bool = False) -> SearchTool:
    """Return the demo corpus tool, or the live web search with retries.

    Demo mode is chosen explicitly with ``demo=True``; the CLI also picks
    it automatically when no search is configured, so the pipeline always
    runs offline. The live tool is wrapped in :class:`RetryingSearchTool`
    so transient web failures are retried with backoff.
    """
    if demo:
        return DemoSearchTool()
    return RetryingSearchTool(DuckDuckGoSearchTool())
