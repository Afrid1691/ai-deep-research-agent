"""AI Deep Research Agent.

A LangGraph team of research agents: a Planner breaks a question into
sub-questions, Researcher agents gather sources in parallel and write
cited notes, and the pipeline renders a sourced Markdown outline. The
Fact-Checker and Writer agents arrive in Week 2. See graph.py for the
pipeline, search.py for the search tool abstraction, and demo_llm.py for
the keyless demo mode.
"""

from .graph import run_research

__all__ = ["run_research"]
__version__ = "0.1.0"
