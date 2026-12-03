"""Deterministic, rule-based stand-in for a chat model.

The demo model lets the whole research pipeline run end to end with no API
key and no network. It reads the same prompts the real model receives,
works out which agent is asking from the ``ROLE:`` marker, and answers in
exactly the JSON shape the agents ask for, so nothing downstream can tell
the difference. Output is fully deterministic: the same question always
produces the same outline.
"""

from __future__ import annotations

import json
import re
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _plan_sub_questions(question: str) -> list[str]:
    """Derive three covering sub-questions from the research question."""
    question = question.strip()
    return [
        f"Background and key concepts: {question}",
        f"Current approaches, tools and techniques for {question}",
        f"Trade-offs, limitations and best practices for {question}",
    ]


def _first_sentence(text: str) -> str:
    """Return the first sentence of a snippet (or the whole snippet)."""
    text = text.strip()
    match = re.search(r"\.\s", text)
    if match:
        return text[: match.start() + 1]
    return text


def _check_claims(findings_json: str, sources_json: str) -> list[dict[str, Any]]:
    """Rule-based fact-checking: a claim is supported when its words
    overlap the cited source's snippet, corroborated when other sources
    share words with it too."""
    try:
        findings = json.loads(findings_json)
    except (json.JSONDecodeError, TypeError):
        return []
    try:
        sources = json.loads(sources_json)
    except (json.JSONDecodeError, TypeError):
        sources = []
    by_number = {
        s["number"]: s for s in sources
        if isinstance(s, dict) and isinstance(s.get("number"), int)
    }
    checks: list[dict[str, Any]] = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        for note in finding.get("notes", []):
            if not isinstance(note, dict):
                continue
            point = str(note.get("point", ""))
            citation = note.get("citation")
            point_words = _content_words(point)
            cited = by_number.get(citation, {}) if isinstance(citation, int) else {}
            cited_words = _content_words(
                f"{cited.get('title', '')} {cited.get('snippet', '')}")
            shared = len(point_words & cited_words)
            if shared >= 3:
                verdict = "supported"
            elif shared >= 1:
                verdict = "partially_supported"
            else:
                verdict = "unsupported"
            corroborated = []
            for number, source in by_number.items():
                if number == citation:
                    continue
                other_words = _content_words(
                    f"{source.get('title', '')} "
                    f"{source.get('snippet', '')}")
                if len(point_words & other_words) >= 3:
                    corroborated.append(number)
            if verdict == "supported":
                reason = (
                    f"Cited source shares {shared} key terms with the "
                    "claim" + (
                        f"; corroborated by source(s) "
                        f"{sorted(corroborated)}"
                        if corroborated else
                        "; no other source corroborates it"))
            elif verdict == "partially_supported":
                reason = (
                    f"Cited source shares only {shared} key term(s) "
                    "with the claim")
            else:
                reason = "Cited source shares no key terms with the claim"
            checks.append({
                "point": point,
                "citation": citation,
                "verdict": verdict,
                "corroborated_by": sorted(corroborated),
                "reason": reason,
            })
    return checks


def _write_report(question: str, findings_json: str,
                  sources_json: str) -> dict[str, Any]:
    """Rule-based writer: one section per sub-question, each verified
    note becoming a cited sentence; the summary states the coverage."""
    try:
        findings = json.loads(findings_json)
    except (json.JSONDecodeError, TypeError):
        findings = []
    try:
        sources = json.loads(sources_json)
    except (json.JSONDecodeError, TypeError):
        sources = []
    total_notes = 0
    sections: list[dict[str, Any]] = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        heading = finding.get("sub_question", "Findings")
        sentences = []
        for note in finding.get("notes", []):
            if not isinstance(note, dict):
                continue
            point = str(note.get("point", "")).strip()
            citation = note.get("citation")
            if not point or not isinstance(citation, int):
                continue
            total_notes += 1
            sentences.append(f"{point} [{citation}]")
        if sentences:
            paragraphs = [" ".join(sentences)]
        else:
            paragraphs = [
                "No verified claims were found for this sub-question."]
        sections.append({"heading": heading, "paragraphs": paragraphs})
    summary = (
        f"This report covers {question}, drawing on {total_notes} "
        f"verified claim(s) from {len(sources)} source(s)."
    )
    return {
        "title": f"Research Report — {question}",
        "summary": summary,
        "sections": sections,
    }


def _content_words(text: str) -> set[str]:
    stopwords = frozenset(
        "how do does did what is are was were why when where which who "
        "whom the a an and or for with of to in on at by from as can could "
        "should would i you we they he she it this that these those there "
        "here about into over under between through after before than then "
        "so such more most other some any no not only own same too very "
        "just also".split()
    )
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in stopwords and len(w) > 2}


def _research_notes(sources_json: str) -> list[dict[str, Any]]:
    try:
        sources = json.loads(sources_json)
    except (json.JSONDecodeError, TypeError):
        return []
    notes = []
    for idx, source in enumerate(sources, start=1):
        snippet = source.get("snippet", "") if isinstance(source, dict) else ""
        title = source.get("title", "") if isinstance(source, dict) else ""
        point = _first_sentence(snippet) if snippet else title
        if point:
            notes.append({"point": point, "citation": idx})
    return notes


class DemoChatModel(BaseChatModel):
    """A chat model that answers research prompts with rule-based JSON."""

    @property
    def _llm_type(self) -> str:  # pragma: no cover - trivial accessor
        return "demo-rule-based"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        role_match = re.search(r"ROLE:\s*([a-z][a-z-]*)", prompt)
        role = role_match.group(1) if role_match else ""

        if role == "planner":
            question_match = re.search(
                r"QUESTION:\n(.*?)\n\nBreak the research", prompt, re.DOTALL)
            question = question_match.group(1).strip() if question_match else ""
            content = json.dumps(
                {"sub_questions": _plan_sub_questions(question)})
        elif role == "researcher":
            sources_match = re.search(
                r"SOURCES:\n(.*)\n\nFor each source", prompt, re.DOTALL)
            payload = sources_match.group(1).strip() if sources_match else "[]"
            content = json.dumps({"notes": _research_notes(payload)})
        elif role == "fact-checker":
            findings_match = re.search(
                r"FINDINGS:\n(.*?)\n\nSOURCES:", prompt, re.DOTALL)
            sources_match = re.search(
                r"SOURCES:\n(.*?)\n\nEach finding", prompt, re.DOTALL)
            findings_payload = (
                findings_match.group(1).strip() if findings_match else "[]")
            sources_payload = (
                sources_match.group(1).strip() if sources_match else "[]")
            content = json.dumps(
                {"checks": _check_claims(findings_payload, sources_payload)})
        elif role == "writer":
            question_match = re.search(
                r"QUESTION:\n(.*?)\n\nFINDINGS:", prompt, re.DOTALL)
            findings_match = re.search(
                r"FINDINGS:\n(.*?)\n\nSOURCES:", prompt, re.DOTALL)
            sources_match = re.search(
                r"SOURCES:\n(.*?)\n\nWrite the final", prompt, re.DOTALL)
            question = (
                question_match.group(1).strip() if question_match else "")
            findings_payload = (
                findings_match.group(1).strip() if findings_match else "[]")
            sources_payload = (
                sources_match.group(1).strip() if sources_match else "[]")
            content = json.dumps(
                _write_report(question, findings_payload, sources_payload))
        else:
            content = json.dumps({})

        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])
