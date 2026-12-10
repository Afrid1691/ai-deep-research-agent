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

from .prompts import FACT_CHECKER_PROMPT, PLANNER_PROMPT, RESEARCHER_PROMPT, WRITER_PROMPT
from .search import SearchError, SearchTool, Source

MAX_SUB_QUESTIONS = 5

VERDICTS = ("supported", "partially_supported", "unsupported")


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
    renderer says so plainly instead of inventing an answer. A search
    that still fails after retries degrades the same way, with the
    failure recorded under ``error`` — one dead sub-question must not
    sink the whole report.
    """
    if not sub_question or not sub_question.strip():
        raise ValueError("sub-question must not be empty")
    try:
        sources: list[Source] = search_tool.search(
            sub_question, max_results=max_results)
    except SearchError as exc:
        return {
            "sub_question": sub_question,
            "sources": [],
            "notes": [],
            "error": str(exc),
        }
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


def check_claims(
    llm: BaseChatModel,
    question: str,
    findings: list[dict[str, Any]],
    sources: list[Source],
) -> list[dict[str, Any]]:
    """Cross-check every Researcher note against its cited source.

    ``findings`` must already carry global citation numbers (see
    ``citations.remap_citations``) and ``sources`` is the consolidated
    list those numbers index into. Returns copies of the findings with
    each note enriched by ``verdict`` (one of ``supported``,
    ``partially_supported``, ``unsupported``), ``corroborated_by`` (other
    global source numbers supporting the same claim) and ``reason``.
    Notes the model returns no verdict for are marked ``unsupported``
    rather than silently trusted.
    """
    if not question or not question.strip():
        raise ValueError("research question must not be empty")
    findings_json = json.dumps(
        [
            {
                "sub_question": f["sub_question"],
                "notes": [
                    {"point": n["point"], "citation": n["citation"]}
                    for n in f.get("notes", [])
                ],
            }
            for f in findings
        ],
        indent=2,
    )
    sources_json = json.dumps(
        [
            {"number": num, "title": s["title"], "url": s["url"],
             "snippet": s["snippet"]}
            for num, s in enumerate(sources, start=1)
        ],
        indent=2,
    )
    prompt = FACT_CHECKER_PROMPT.format(
        question=question.strip(),
        findings_json=findings_json,
        sources_json=sources_json,
    )
    reply = llm.invoke(prompt)
    parsed = _parse_json_reply(str(reply.content), "checks list")
    raw_checks = parsed.get("checks")
    if not isinstance(raw_checks, list):
        raise AgentError(
            "fact-checker returned no checks list: "
            f"{str(reply.content)[:200]}")
    by_point: dict[str, dict[str, Any]] = {}
    for check in raw_checks:
        if not isinstance(check, dict):
            continue
        point = str(check.get("point", "")).strip()
        verdict = check.get("verdict")
        if not point or verdict not in VERDICTS:
            continue
        corroborated = check.get("corroborated_by", [])
        if not isinstance(corroborated, list):
            corroborated = []
        corroborated = sorted({
            int(num) for num in corroborated
            if isinstance(num, int) and 1 <= num <= len(sources)
        })
        by_point[point] = {
            "verdict": verdict,
            "corroborated_by": corroborated,
            "reason": str(check.get("reason", "")).strip(),
        }
    checked: list[dict[str, Any]] = []
    for finding in findings:
        notes: list[dict[str, Any]] = []
        for note in finding.get("notes", []):
            verdict = by_point.get(note["point"])
            if verdict is None:
                verdict = {
                    "verdict": "unsupported",
                    "corroborated_by": [],
                    "reason": "fact-checker returned no verdict for "
                              "this claim",
                }
            notes.append({**note, **verdict})
        checked.append({**finding, "notes": notes})
    return checked


def write_report(
    llm: BaseChatModel,
    question: str,
    findings: list[dict[str, Any]],
    sources: list[Source],
) -> dict[str, Any]:
    """Turn checked findings into the final report content.

    Only notes with verdict ``supported`` or ``partially_supported``
    reach the Writer; ``unsupported`` notes are excluded from the
    report (they stay in the checked findings for inspection). Returns
    ``{"title": ..., "summary": ..., "sections": [{"heading": ...,
    "paragraphs": [...]}]}`` with inline ``[n]`` citations into
    ``sources``; citation markers pointing outside the source list are
    stripped rather than published.
    """
    if not question or not question.strip():
        raise ValueError("research question must not be empty")
    verified = [
        {
            "sub_question": f["sub_question"],
            "notes": [
                {"point": n["point"], "citation": n["citation"],
                 "verdict": n.get("verdict", "unsupported")}
                for n in f.get("notes", [])
                if n.get("verdict") in ("supported", "partially_supported")
            ],
        }
        for f in findings
    ]
    findings_json = json.dumps(verified, indent=2)
    sources_json = json.dumps(
        [
            {"number": num, "title": s["title"], "url": s["url"]}
            for num, s in enumerate(sources, start=1)
        ],
        indent=2,
    )
    prompt = WRITER_PROMPT.format(
        question=question.strip(),
        findings_json=findings_json,
        sources_json=sources_json,
    )
    reply = llm.invoke(prompt)
    parsed = _parse_json_reply(str(reply.content), "report object")
    title = str(parsed.get("title", "")).strip()
    summary = str(parsed.get("summary", "")).strip()
    raw_sections = parsed.get("sections")
    if not title or not summary or not isinstance(raw_sections, list):
        raise AgentError(
            "writer returned an incomplete report: "
            f"{str(reply.content)[:200]}")
    sections: list[dict[str, Any]] = []
    for section in raw_sections:
        if not isinstance(section, dict):
            continue
        heading = str(section.get("heading", "")).strip()
        paragraphs = section.get("paragraphs")
        if not heading or not isinstance(paragraphs, list):
            continue
        cleaned = [
            _sanitize_citations(str(p).strip(), len(sources))
            for p in paragraphs if str(p).strip()
        ]
        if cleaned:
            sections.append({"heading": heading, "paragraphs": cleaned})
    if not sections:
        raise AgentError(
            "writer returned no usable sections: "
            f"{str(reply.content)[:200]}")
    return {"title": title, "summary": summary, "sections": sections}


def _sanitize_citations(paragraph: str, source_count: int) -> str:
    """Drop ``[n]`` markers that point outside the source list, so the
    report never cites a source that does not exist."""
    def keep(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return match.group(0) if 1 <= number <= source_count else ""
    return re.sub(r"\[(\d+)\]", keep, paragraph)
