"""The Planner and Researcher agents.

The Planner breaks a research question into focused sub-questions. Each
Researcher takes one sub-question, searches for sources, and turns what
the sources say into short notes with citations.

Both agents talk to the model through the same prompts whether the model
is the real one or the rule-based demo stand-in, and both parse the model's
JSON reply strictly — a reply that is not JSON in the expected shape is an
error, not something to guess at.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from .prompts import PLANNER_PROMPT, RESEARCHER_PROMPT
from .search import SearchTool, Source

MAX_SUB_QUESTIONS = 5


class AgentError(RuntimeError):
    """Raised when an agent's model reply cannot be used."""


def _parse_json_reply(content: str, expected: str) -> dict[str, Any]:
    """Parse a model reply as JSON, tolerating a markdown code fence."""
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentError(
            f"model reply was not valid JSON (expected {expected}): {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AgentError(
            f"model reply was not a JSON object (expected {expected})")
    return parsed


def plan_sub_questions(llm: BaseChatModel, question: str) -> list[str]:
    """Ask the Planner for the sub-questions covering ``question``."""
    if not question or not question.strip():
        raise ValueError("research question must not be empty")
    prompt = PLANNER_PROMPT.format(question=question.strip())
    reply = llm.invoke(prompt)
    parsed = _parse_json_reply(str(reply.content), "sub_questions list")
    sub_questions = parsed.get("sub_questions")
    if not isinstance(sub_questions, list) or not sub_questions:
        raise AgentError(
            "planner returned no sub-questions: "
            f"{str(reply.content)[:200]}")
    cleaned = [str(item).strip() for item in sub_questions
               if str(item).strip()]
    if not cleaned:
        raise AgentError("planner returned only empty sub-questions")
    return cleaned[:MAX_SUB_QUESTIONS]


def research_sub_question(
    llm: BaseChatModel,
    search_tool: SearchTool,
    sub_question: str,
    max_results: int = 5,
) -> dict[str, Any]:
    """Search for one sub-question and turn the sources into cited notes.

    Returns ``{"sub_question": ..., "sources": [...], "notes": [...]}``.
    When the search finds nothing, ``notes`` is empty and the outline
    renderer says so plainly instead of inventing an answer.
    """
    if not sub_question or not sub_question.strip():
        raise ValueError("sub-question must not be empty")
    sources: list[Source] = search_tool.search(
        sub_question, max_results=max_results)
    if not sources:
        return {"sub_question": sub_question, "sources": [], "notes": []}
    sources_json = json.dumps(
        [
            {"title": s["title"], "url": s["url"], "snippet": s["snippet"]}
            for s in sources
        ],
        indent=2,
    )
    prompt = RESEARCHER_PROMPT.format(
        sub_question=sub_question, sources_json=sources_json)
    reply = llm.invoke(prompt)
    parsed = _parse_json_reply(str(reply.content), "notes list")
    raw_notes = parsed.get("notes")
    if not isinstance(raw_notes, list):
        raise AgentError(
            "researcher returned no notes list: "
            f"{str(reply.content)[:200]}")
    notes: list[dict[str, Any]] = []
    for note in raw_notes:
        if not isinstance(note, dict):
            continue
        point = str(note.get("point", "")).strip()
        citation = note.get("citation")
        if not point or not isinstance(citation, int):
            continue
        if not 1 <= citation <= len(sources):
            continue
        notes.append({"point": point, "citation": citation})
    return {"sub_question": sub_question, "sources": sources, "notes": notes}
