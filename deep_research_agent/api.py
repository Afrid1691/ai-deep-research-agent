"""FastAPI service for the deep research agent.

Endpoints:

- ``GET /health`` — liveness check.
- ``POST /research`` — run the full pipeline and return the report, the
  consolidated sources, and the per-agent progress events.
- ``POST /research/stream`` — same run, streamed as newline-delimited
  JSON: one progress event per finished agent (planner, researchers,
  fact-checker, writer), then a final ``done`` event carrying the full
  result. If the run fails mid-stream, the last line is an ``error``
  event instead (the HTTP status is already 200 once streaming starts).

Run it with::

    uvicorn deep_research_agent.api:app --port 8000
    # or
    python -m deep_research_agent.api

Demo mode (``"demo": true``, or simply no ``OPENAI_API_KEY`` set) runs
the whole pipeline offline with the rule-based model and canned
sources, exactly like the CLI.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .agents import AgentError
from .graph import iter_research, run_research
from .search import SearchError


class ResearchRequest(BaseModel):
    """Body of ``POST /research`` (and ``/research/stream``)."""

    question: str = Field(
        ...,
        description="The research question to answer.",
        examples=["How do multi-agent systems coordinate work with LangGraph?"],
    )
    demo: bool = Field(
        False,
        description="Run offline with the rule-based demo model and "
                    "canned sources. Also the automatic fallback when "
                    "OPENAI_API_KEY is not set.",
    )
    max_results: int = Field(
        5, ge=1, le=10,
        description="Maximum sources gathered per sub-question (1-10).",
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must be at least 3 characters")
        return value


class SourceOut(BaseModel):
    title: str
    url: str
    snippet: str


class ProgressEvent(BaseModel):
    stage: str
    status: str
    detail: str


class ResearchResponse(BaseModel):
    demo: bool
    question: str
    sub_questions: list[str]
    sources: list[SourceOut]
    report: str
    progress: list[ProgressEvent]


Runner = Callable[..., dict[str, Any]]
Streamer = Callable[..., Iterator[dict[str, Any]]]


def create_app(runner: Runner = run_research,
               streamer: Streamer = iter_research) -> FastAPI:
    """Build the FastAPI app around a pipeline runner/streamer.

    The runner and streamer are injectable so tests can exercise the
    HTTP layer (validation, error mapping, streaming) without a model.
    """
    app = FastAPI(
        title="AI Deep Research Agent",
        description="A LangGraph team of agents — Planner, Researchers, "
                    "Fact-Checker, Writer — that researches a question "
                    "and returns a cited Markdown report.",
        version=__version__,
    )

    @app.exception_handler(SearchError)
    @app.exception_handler(AgentError)
    async def upstream_error(_request: Request,
                             exc: Exception) -> JSONResponse:
        # Search/model failures are upstream problems, not bad requests.
        return JSONResponse(
            status_code=502,
            content={"detail": f"research pipeline failed: {exc}"},
        )

    @app.exception_handler(ValueError)
    async def bad_value(_request: Request,
                        exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__,
                "demo_available": True}

    @app.get("/")
    def index() -> dict[str, Any]:
        return {
            "service": "AI Deep Research Agent",
            "version": __version__,
            "endpoints": {
                "GET /health": "liveness check",
                "POST /research": "run research, return the cited report",
                "POST /research/stream": "same, streamed progress events "
                                         "(NDJSON)",
            },
            "docs": "/docs",
        }

    @app.post("/research", response_model=ResearchResponse)
    def research(body: ResearchRequest) -> dict[str, Any]:
        # A plain def endpoint: FastAPI runs it in a threadpool, so the
        # blocking pipeline never stalls the event loop.
        result = runner(body.question, demo=body.demo,
                        max_results=body.max_results)
        return {
            "demo": result["demo"],
            "question": result["question"],
            "sub_questions": result["sub_questions"],
            "sources": result["sources"],
            "report": result["report"],
            "progress": result.get("progress", []),
        }

    @app.post("/research/stream")
    def research_stream(body: ResearchRequest) -> StreamingResponse:
        def events() -> Iterator[str]:
            try:
                for event in streamer(body.question, demo=body.demo,
                                      max_results=body.max_results):
                    yield json.dumps(event) + "\n"
            except (SearchError, AgentError, ValueError) as exc:
                yield json.dumps({
                    "stage": "error", "status": "failed",
                    "detail": f"research pipeline failed: {exc}",
                }) + "\n"

        return StreamingResponse(events(),
                                 media_type="application/x-ndjson")

    return app


app = create_app()


def main() -> None:  # pragma: no cover - thin uvicorn launcher
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
