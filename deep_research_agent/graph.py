"""LangGraph orchestration for the research team.

The graph fans the Planner's sub-questions out to Researcher agents that
run in parallel, then joins at an outline step that renders the sourced
outline:

    START ─> planner ─┬─> researcher ─┐
                      ├─> researcher ─┼─> outline ─> END
                      └─> researcher ─┘

Source gathering and note-writing happen in the Researcher agents; the
outline step is deterministic Markdown rendering, so the shape of the
output never depends on the model. The Fact-Checker and Writer agents
arrive in Week 2; this week the outline is the report.
"""

from __future__ import annotations

import operator
import os
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import plan_sub_questions, research_sub_question
from .demo_llm import DemoChatModel
from .search import SearchTool, get_search_tool


class ResearchState(TypedDict, total=False):
    question: str
    sub_question: str
    sub_questions: list[str]
    findings: Annotated[list[dict[str, Any]], operator.add]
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
    builder.add_node("outline", _outline_node)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", _fan_out)
    builder.add_edge("researcher", "outline")
    builder.add_edge("outline", END)
    return builder.compile()


def run_research(question: str, demo: bool = False,
                 max_results: int = 5) -> dict[str, Any]:
    """Run the full research pipeline and return the result.

    The result dict has ``demo`` (True when the rule-based demo model and
    canned sources produced the outline), ``question``, ``sub_questions``,
    ``findings`` (one per sub-question, each with ``sources`` and cited
    ``notes``), and ``outline`` (the rendered Markdown).
    """
    if not question or not question.strip():
        raise ValueError("research question must not be empty")
    llm = get_llm(demo=demo)
    search_tool = get_search_tool(demo=using_demo(llm))
    graph = build_graph(llm, search_tool, max_results=max_results)
    result = graph.invoke({"question": question.strip()})
    return {
        "demo": using_demo(llm),
        "question": question.strip(),
        "sub_questions": result.get("sub_questions", []),
        "findings": result.get("findings", []),
        "outline": result.get("outline", ""),
    }
