"""LangGraph orchestration for the research team.

The graph fans the Planner's sub-questions out to Researcher agents that
run in parallel, then the Fact-Checker cross-checks every note against
its cited source, and the Writer turns the verified findings into the
full Markdown report:

    START ─> planner ─┬─> researcher ─┐
                      ├─> researcher ─┼─> fact-checker ─> writer ─> END
                      └─> researcher ─┘

Source gathering and note-writing happen in the Researcher agents; the
Fact-Checker verifies each claim and the Writer writes the report, but
the report's shape is deterministic Markdown rendering, so its structure
never depends on the model. The outline step from Week 1 is kept as a
legacy renderer; the report is the output now.
"""

from __future__ import annotations

import operator
import os
from collections.abc import Iterator
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import (
    check_claims,
    plan_sub_questions,
    research_sub_question,
    write_report,
)
from .citations import consolidate_sources, remap_citations
from .demo_llm import DemoChatModel
from .search import SearchTool, Source, get_search_tool


class ResearchState(TypedDict, total=False):
    question: str
    sub_question: str
    sub_questions: list[str]
    findings: Annotated[list[dict[str, Any]], operator.add]
    sources: list[Source]
    checked_findings: list[dict[str, Any]]
    report: str
    outline: str


def get_llm(demo: bool = False) -> BaseChatModel:
    """Return the demo model, or ChatOpenAI when a real key is available.

    Demo mode is chosen explicitly with ``demo=True``, and automatically
    when OPENAI_API_KEY is not set, so the pipeline always runs.
    """
    if demo or not os.environ.get("OPENAI_API_KEY"):
        return DemoChatModel()
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )


def using_demo(llm: BaseChatModel) -> bool:
    return isinstance(llm, DemoChatModel)


def _planner_node(llm: BaseChatModel):
    def node(state: ResearchState) -> dict[str, Any]:
        sub_questions = plan_sub_questions(llm, state["question"])
        return {"sub_questions": sub_questions}

    return node


def _fan_out(state: ResearchState) -> list[Send]:
    return [
        Send("researcher", {"sub_question": sub_question})
        for sub_question in state.get("sub_questions", [])
    ]


def _researcher_node(llm: BaseChatModel, search_tool: SearchTool,
                     max_results: int):
    def node(state: ResearchState) -> dict[str, Any]:
        finding = research_sub_question(
            llm, search_tool, state["sub_question"],
            max_results=max_results)
        return {"findings": [finding]}

    return node


def _fact_checker_node(llm: BaseChatModel):
    def node(state: ResearchState) -> dict[str, Any]:
        findings = sorted(
            state.get("findings", []),
            key=lambda f: state.get("sub_questions", []).index(
                f["sub_question"])
            if f["sub_question"] in state.get("sub_questions", []) else 0,
        )
        sources, remap = consolidate_sources(
            findings, state["question"])
        checked = check_claims(
            llm, state["question"],
            remap_citations(findings, remap), sources)
        return {
            "sources": sources,
            "checked_findings": [
                {**finding, "sources": sources} for finding in checked
            ],
        }

    return node


def _writer_node(llm: BaseChatModel):
    def node(state: ResearchState) -> dict[str, Any]:
        report_content = write_report(
            llm,
            state["question"],
            state.get("checked_findings", []),
            state.get("sources", []),
        )
        report = render_report(
            report_content["title"],
            report_content["summary"],
            report_content["sections"],
            state.get("sources", []),
        )
        return {"report": report, "outline": report}

    return node


def _outline_node(state: ResearchState) -> dict[str, Any]:
    findings = sorted(
        state.get("findings", []),
        key=lambda f: state.get("sub_questions", []).index(
            f["sub_question"])
        if f["sub_question"] in state.get("sub_questions", []) else 0,
    )
    outline = render_outline(
        state["question"], state.get("sub_questions", []), findings)
    return {"outline": outline}


def render_report(title: str, summary: str,
                    sections: list[dict[str, Any]],
                    sources: list[Source]) -> str:
    """Render the Writer's content as the final Markdown report, with a
    single consolidated Sources section at the end."""
    lines = [f"# {title.strip()}", "", summary.strip(), ""]
    for section in sections:
        lines.append(f"## {section['heading']}")
        lines.append("")
        paragraphs = section.get("paragraphs", [])
        if not paragraphs:
            lines.append(
                "_No verified claims were found for this sub-question._")
            lines.append("")
            continue
        for paragraph in paragraphs:
            lines.append(paragraph)
            lines.append("")
    lines.append("## Sources")
    lines.append("")
    if not sources:
        lines.append("_No sources were cited._")
        lines.append("")
    for num, source in enumerate(sources, start=1):
        lines.append(f"- [{num}] {source['title']} — {source['url']}")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_outline(question: str, sub_questions: list[str],
                   findings: list[dict[str, Any]]) -> str:
    """Render the Planner's sub-questions and Researchers' notes as Markdown."""
    lines = [f"# Research Outline — {question.strip()}", ""]
    by_sub = {f["sub_question"]: f for f in findings}
    for idx, sub_question in enumerate(sub_questions, start=1):
        lines.append(f"## {idx}. {sub_question}")
        lines.append("")
        finding = by_sub.get(sub_question)
        if finding is None:
            lines.append("_No research was run for this sub-question._")
            lines.append("")
            continue
        if not finding["notes"]:
            lines.append(
                "_No sources found for this sub-question; "
                "nothing to report yet._")
            lines.append("")
            continue
        for note in finding["notes"]:
            lines.append(f"- {note['point']} [{note['citation']}]")
        lines.append("")
        lines.append("Sources:")
        for num, source in enumerate(finding["sources"], start=1):
            lines.append(f"- [{num}] {source['title']} — {source['url']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_graph(llm: BaseChatModel, search_tool: SearchTool,
                max_results: int = 5):
    """Compile the research graph around a given model and search tool."""
    builder = StateGraph(ResearchState)
    builder.add_node("planner", _planner_node(llm))
    builder.add_node(
        "researcher",
        _researcher_node(llm, search_tool, max_results))
    builder.add_node("fact-checker", _fact_checker_node(llm))
    builder.add_node("writer", _writer_node(llm))
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", _fan_out)
    builder.add_edge("researcher", "fact-checker")
    builder.add_edge("fact-checker", "writer")
    builder.add_edge("writer", END)
    return builder.compile()


def _progress_event(node: str, update: dict[str, Any],
                    state: dict[str, Any]) -> dict[str, Any]:
    """Summarise one finished graph node as a progress event."""
    if node == "planner":
        detail = f"Planned {len(update.get('sub_questions', []))} sub-questions"
    elif node == "researcher":
        findings = update.get("findings", [])
        finding = findings[0] if findings else {}
        if finding.get("error"):
            detail = (f"Search failed for {finding.get('sub_question', '')!r}; "
                      "continuing without it")
        else:
            detail = (f"Researched {finding.get('sub_question', '')!r}: "
                      f"{len(finding.get('notes', []))} cited note(s) from "
                      f"{len(finding.get('sources', []))} source(s)")
    elif node == "fact-checker":
        checked = update.get("checked_findings", [])
        notes = [n for f in checked for n in f.get("notes", [])]
        verified = sum(
            1 for n in notes
            if n.get("verdict") in ("supported", "partially_supported"))
        detail = (f"Fact-checked {len(notes)} claim(s); {verified} verified "
                  f"against {len(update.get('sources', []))} source(s)")
    elif node == "writer":
        detail = "Wrote the Markdown report"
    else:  # pragma: no cover - future nodes still report progress
        detail = f"Finished {node}"
    return {"stage": node, "status": "completed", "detail": detail}


def iter_research(question: str, demo: bool = False,
                  max_results: int = 5) -> Iterator[dict[str, Any]]:
    """Run the pipeline, yielding a progress event as each agent finishes.

    Events are ``{"stage", "status", "detail"}`` dicts in pipeline order
    (planner, one researcher event per sub-question, fact-checker,
    writer). The final event has ``stage == "done"`` and carries the
    full result dict under ``result`` — the same dict
    :func:`run_research` returns, including the ``progress`` list.
    """
    if not question or not question.strip():
        raise ValueError("research question must not be empty")
    question = question.strip()
    llm = get_llm(demo=demo)
    search_tool = get_search_tool(demo=using_demo(llm))
    graph = build_graph(llm, search_tool, max_results=max_results)

    state: dict[str, Any] = {"question": question, "findings": []}
    progress: list[dict[str, Any]] = []
    yield {"stage": "started", "status": "running",
           "detail": f"Researching {question!r}"
                     + (" (demo mode)" if using_demo(llm) else "")}
    for chunk in graph.stream({"question": question},
                              stream_mode="updates"):
        for node, update in chunk.items():
            if update is None:
                continue
            # Parallel researcher tasks may arrive as a list of updates.
            updates = update if isinstance(update, list) else [update]
            for single in updates:
                if not isinstance(single, dict):
                    continue
                for key, value in single.items():
                    if key == "findings":
                        state["findings"].extend(value)
                    else:
                        state[key] = value
                event = _progress_event(node, single, state)
                progress.append(event)
                yield event

    result = {
        "demo": using_demo(llm),
        "question": question,
        "sub_questions": state.get("sub_questions", []),
        "findings": state.get("findings", []),
        "sources": state.get("sources", []),
        "checked_findings": state.get("checked_findings", []),
        "report": state.get("report", ""),
        "outline": state.get("outline", ""),
        "progress": progress,
    }
    yield {"stage": "done", "status": "completed",
           "detail": "Research complete", "result": result}


def run_research(question: str, demo: bool = False,
                 max_results: int = 5) -> dict[str, Any]:
    """Run the full research pipeline and return the result.

    The result dict has ``demo`` (True when the rule-based demo model and
    canned sources produced the report), ``question``, ``sub_questions``,
    ``findings`` (one per sub-question, each with its local ``sources``
    and cited ``notes``), ``sources`` (the consolidated, deduplicated
    and ranked source list), ``checked_findings`` (the findings with
    global citations and a Fact-Checker ``verdict`` on every note),
    ``report`` (the full Markdown report), ``outline`` (kept as an
    alias of ``report`` for Week 1 callers), and ``progress`` (one event
    per finished agent, as yielded by :func:`iter_research`).
    """
    result: dict[str, Any] | None = None
    for event in iter_research(question, demo=demo,
                               max_results=max_results):
        if event["stage"] == "done":
            result = event["result"]
    assert result is not None  # iter_research always ends with "done"
    return result
