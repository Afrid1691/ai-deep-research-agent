"""Command line entry point.

Examples:
    python -m deep_research_agent "How do multi-agent systems coordinate work with LangGraph?" --demo
    python -m deep_research_agent --question "What is hybrid search?" --demo --output outline.md
    python -m deep_research_agent "What is RAG?" --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .graph import run_research


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep_research_agent",
        description="Research a question with a team of AI agents "
                    "and print a sourced outline.")
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("question", nargs="?", metavar="QUESTION",
                          help="The research question to answer")
    question.add_argument("--question", metavar="QUESTION",
                          help="The research question to answer")
    parser.add_argument("--demo", action="store_true",
                        help="Use the built-in rule-based demo model and "
                             "canned sources (no API key, no network). "
                             "Also the default when OPENAI_API_KEY is not set.")
    parser.add_argument("--output", metavar="PATH",
                        help="Write the Markdown outline to this file")
    parser.add_argument("--json", action="store_true",
                        help="Print the full result as JSON instead of Markdown")
    parser.add_argument("--max-results", metavar="N", type=int, default=5,
                        help="Maximum sources per sub-question (default: 5)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    question = args.question

    try:
        result = run_research(question, demo=args.demo,
                              max_results=args.max_results)
    except Exception as exc:  # search failures and bad model replies land here
        print(f"Research failed: {exc}", file=sys.stderr)
        return 1

    if result["demo"]:
        print("Note: running in demo mode (rule-based stand-in model and "
              "canned sources, no API key or network used). Set "
              "OPENAI_API_KEY for real model research.",
              file=sys.stderr)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["outline"])

    if args.output:
        Path(args.output).write_text(result["outline"], encoding="utf-8")
        print(f"Markdown outline written to {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
