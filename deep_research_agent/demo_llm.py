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
        role_match = re.search(r"ROLE:\s*(\w+)", prompt)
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
        else:
            content = json.dumps({})

        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])
