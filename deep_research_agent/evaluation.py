"""LLM-as-a-judge evaluation for research reports.

Week 4 quality pass: run the pipeline on a small set of sample
questions and score each report with a judge model on four criteria
(relevance, grounding, coverage, coherence), each 1-5. With a real
``OPENAI_API_KEY`` the judge is the real model; in demo mode the
rule-based stand-in scores the same rubric heuristically (citation
density, section structure, question-term overlap), so the whole
evaluation still runs offline with no key and stays deterministic.

    python -m deep_research_agent.evaluation --demo
    python -m deep_research_agent.evaluation --demo --output examples/evaluation_results.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from .agents import AgentError, _parse_json_reply
from .graph import get_llm, run_research, using_demo
from .prompts import JUDGE_PROMPT

CRITERIA = ("relevance", "grounding", "coverage", "coherence")

# Sample questions span the demo corpus topics, so demo-mode scores are
# meaningful; with a real key the same set exercises live search.
SAMPLE_QUESTIONS = [
    "How do multi-agent systems coordinate work with LangGraph?",
    "What is hybrid search and why combine BM25 with dense retrieval?",
    "How does retrieval-augmented generation keep answers grounded?",
    "How reliable is LLM-as-a-judge for evaluating AI agents?",
    "Why use FastAPI to serve an agent pipeline?",
]


def judge_report(llm: BaseChatModel, question: str, report: str,
                 sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one report with the judge model.

    Returns ``{"scores": {criterion: 1-5, ...}, "overall": mean,
    "rationale": str}``. Scores outside 1-5 are clamped; a reply
    missing a criterion is an error, never silently defaulted.
    """
    if not question.strip() or not report.strip():
        raise ValueError("question and report must not be empty")
    sources_json = json.dumps(
        [{"number": num, "title": s.get("title", ""),
          "url": s.get("url", "")}
         for num, s in enumerate(sources, start=1)],
        indent=2,
    )
    prompt = JUDGE_PROMPT.format(
        question=question.strip(), report=report.strip(),
        sources_json=sources_json)
    reply = llm.invoke(prompt)
    parsed = _parse_json_reply(str(reply.content), "judge scores")
    raw_scores = parsed.get("scores")
    if not isinstance(raw_scores, dict):
        raise AgentError(
            "judge returned no scores object: "
            f"{str(reply.content)[:200]}")
    scores: dict[str, int] = {}
    for criterion in CRITERIA:
        value = raw_scores.get(criterion)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise AgentError(
                f"judge returned no numeric {criterion} score: "
                f"{str(reply.content)[:200]}")
        scores[criterion] = max(1, min(5, round(value)))
    return {
        "scores": scores,
        "overall": round(sum(scores.values()) / len(scores), 2),
        "rationale": str(parsed.get("rationale", "")).strip(),
    }


def run_evaluation(demo: bool = False,
                   questions: list[str] | None = None,
                   max_results: int = 5) -> dict[str, Any]:
    """Run the pipeline + judge over ``questions`` and aggregate.

    Returns ``{"demo": bool, "results": [...], "averages": {...}}``
    where each result carries the question, per-criterion scores,
    overall, rationale, and source/claim counts from the run.
    """
    questions = list(SAMPLE_QUESTIONS) if questions is None \
        else list(questions)
    if not questions:
        raise ValueError("at least one evaluation question is required")
    llm = get_llm(demo=demo)
    is_demo = using_demo(llm)
    results: list[dict[str, Any]] = []
    for question in questions:
        run = run_research(question, demo=is_demo,
                           max_results=max_results)
        verdict = judge_report(llm, question, run["report"],
                               run["sources"])
        verified = sum(
            1 for finding in run["checked_findings"]
            for note in finding.get("notes", [])
            if note.get("verdict") in ("supported", "partially_supported"))
        results.append({
            "question": question,
            **verdict,
            "sources": len(run["sources"]),
            "verified_claims": verified,
        })
    averages = {
        criterion: round(
            sum(r["scores"][criterion] for r in results) / len(results), 2)
        for criterion in CRITERIA
    }
    averages["overall"] = round(
        sum(r["overall"] for r in results) / len(results), 2)
    return {"demo": is_demo, "results": results, "averages": averages}


def render_evaluation_markdown(evaluation: dict[str, Any]) -> str:
    """Render an evaluation run as a Markdown scorecard."""
    mode = "demo mode (rule-based judge)" if evaluation["demo"] \
        else "real model judge"
    lines = [
        "# Evaluation results",
        "",
        f"LLM-as-a-judge scores (1-5) over "
        f"{len(evaluation['results'])} sample questions, {mode}.",
        "",
        "| Question | Relevance | Grounding | Coverage | Coherence | "
        "Overall | Sources | Verified claims |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in evaluation["results"]:
        s = result["scores"]
        lines.append(
            f"| {result['question']} | {s['relevance']} | "
            f"{s['grounding']} | {s['coverage']} | {s['coherence']} | "
            f"{result['overall']:.2f} | {result['sources']} | "
            f"{result['verified_claims']} |")
    avg = evaluation["averages"]
    lines.append(
        f"| **Average** | **{avg['relevance']:.2f}** | "
        f"**{avg['grounding']:.2f}** | **{avg['coverage']:.2f}** | "
        f"**{avg['coherence']:.2f}** | **{avg['overall']:.2f}** | | |")
    lines += ["", "## Judge rationales", ""]
    for result in evaluation["results"]:
        lines.append(f"- **{result['question']}** — {result['rationale']}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="deep_research_agent.evaluation",
        description="Score sample-question reports with an "
                    "LLM-as-a-judge rubric.")
    parser.add_argument("--demo", action="store_true",
                        help="Use the rule-based demo model/judge "
                             "(no API key, no network). Also the "
                             "default when OPENAI_API_KEY is not set.")
    parser.add_argument("--output", metavar="PATH",
                        help="Write the Markdown scorecard to this file")
    parser.add_argument("--json", action="store_true",
                        help="Print the full evaluation as JSON")
    args = parser.parse_args(argv)
    try:
        evaluation = run_evaluation(demo=args.demo)
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    if evaluation["demo"]:
        print("Note: running in demo mode (rule-based stand-in judge). "
              "Set OPENAI_API_KEY for real model judging.",
              file=sys.stderr)
    markdown = render_evaluation_markdown(evaluation)
    print(json.dumps(evaluation, indent=2) if args.json else markdown)
    if args.output:
        Path(args.output).write_text(markdown, encoding="utf-8")
        print(f"Scorecard written to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
