"""AI Deep Research Agent.

A LangGraph team of research agents: a Planner breaks a question into
sub-questions, Researcher agents gather sources in parallel and write
cited notes, a Fact-Checker cross-checks every claim against its cited
source, and a Writer produces the full Markdown report with a
consolidated Sources section. See graph.py for the pipeline, api.py for
the FastAPI service, search.py for the search tool abstraction (with
retries), citations.py for source dedupe and ranking,
evaluation.py for LLM-as-a-judge scoring, and demo_llm.py for the
keyless demo mode.
"""

from .evaluation import judge_report, run_evaluation
from .graph import iter_research, run_research

__all__ = ["iter_research", "judge_report",
           "run_evaluation", "run_research"]
__version__ = "0.4.0"
