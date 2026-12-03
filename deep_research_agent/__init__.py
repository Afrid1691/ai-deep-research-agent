"""AI Deep Research Agent.

A LangGraph team of research agents: a Planner breaks a question into
sub-questions, Researcher agents gather sources in parallel and write
cited notes, a Fact-Checker cross-checks every claim against its cited
source, and a Writer produces the full Markdown report with a
consolidated Sources section. See graph.py for the pipeline, search.py
for the search tool abstraction, citations.py for source dedupe and
ranking, and demo_llm.py for the keyless demo mode.
"""

from .graph import run_research

__all__ = ["run_research"]
__version__ = "0.1.0"
