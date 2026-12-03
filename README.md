# AI Deep Research Agent

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A team of AI agents that researches a question the way a real researcher
would: a Planner breaks the question into focused sub-questions,
Researcher agents gather sources for each one in parallel, a
Fact-Checker cross-checks every claim against its cited source, and a
Writer produces a structured Markdown report with citations.

- **Planner** — splits the question into three covering sub-questions:
  background and key concepts, current approaches and tools, and
  trade-offs and best practices.
- **Researchers** — one per sub-question, running in parallel. Each
  searches for sources and writes short notes with citations.
- **Fact-Checker** — verifies every note against the source it cites
  and records which other sources corroborate it. Claims no source
  backs are dropped from the report, never published.
- **Writer** — turns the verified notes into the final report: a
  summary, one section per sub-question, and a single consolidated
  Sources section. Sources are deduplicated by URL and ranked by how
  many sub-questions cite them, so one `[n]` means the same source
  everywhere in the report.

The pipeline is orchestrated with **LangGraph**, the agents talk to the
model through **LangChain**, and the whole thing is available as a CLI.
A **FastAPI** service lands in Week 3 (see Roadmap).

## Try it in 30 seconds (no API key needed)

Demo mode swaps the language model for a built-in, rule-based stand-in
and the web search for a small canned corpus, so the full pipeline runs
offline with nothing to configure:

```bash
git clone https://github.com/Afrid1691/ai-deep-research-agent.git
cd ai-deep-research-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m deep_research_agent "How do multi-agent systems coordinate work with LangGraph?" --demo
```

The sample question is in
[examples/sample_question.txt](examples/sample_question.txt) and the
report it produces is in
[examples/expected_report.md](examples/expected_report.md) (the Week 1
sourced outline is still in
[examples/expected_outline.md](examples/expected_outline.md)).

Demo mode is also the automatic fallback whenever `OPENAI_API_KEY` is
not set, and the CLI says so when it happens. With a key set, the same
command runs the real model and a live DuckDuckGo web search instead.

## How it works

```mermaid
flowchart TD
    A["Research question"] --> B["Planner<br/>3 sub-questions"]
    B --> C["Researcher<br/>search + cited notes"]
    B --> D["Researcher<br/>search + cited notes"]
    B --> E["Researcher<br/>search + cited notes"]
    C --> F["Fact-Checker<br/>verify claims, drop ungrounded"]
    D --> F
    E --> F
    F --> G["Writer<br/>full report + Sources"]
```

The search tool is an abstraction (`deep_research_agent/search.py`):
the pipeline only ever calls `search(query, max_results)`, so a new
source — Tavily, Serper, an internal index — plugs in without touching
the agents. The demo corpus scores sources by keyword overlap and is
fully deterministic.

Citation tracking (`deep_research_agent/citations.py`) consolidates the
sources all Researchers cited into one deduplicated, ranked list before
fact-checking: the same URL is one source no matter how many
sub-questions cite it, and every `[n]` in the report points at the same
entry in the single Sources section.

When a sub-question finds no sources, or none of its claims check out,
the report says so plainly instead of inventing an answer.

## Usage

```bash
# Sourced report on stdout (demo mode)
python -m deep_research_agent "What is hybrid search?" --demo

# Real model + live web search (needs OPENAI_API_KEY)
python -m deep_research_agent "What is hybrid search?"

# Save the report, or get the full result as JSON
python -m deep_research_agent "What is RAG?" --demo --output report.md
python -m deep_research_agent "What is RAG?" --demo --json

# Fewer sources per sub-question
python -m deep_research_agent "What is RAG?" --demo --max-results 3
```

## Project layout

```
deep_research_agent/
  __init__.py        # run_research entry point
  __main__.py        # python -m deep_research_agent
  agents.py          # Planner, Researcher, Fact-Checker + Writer agents
  citations.py       # source dedupe, ranking, citation renumbering
  cli.py             # command line entry point
  demo_llm.py        # rule-based stand-in chat model
  graph.py           # LangGraph: planner -> researchers -> fact-checker -> writer
  prompts.py         # agent prompt templates
  search.py          # search tool abstraction + demo corpus + DuckDuckGo
examples/
  sample_question.txt
  expected_outline.md   # Week 1 outline for the sample question
  expected_report.md    # Week 2 report for the sample question
tests/
  test_research.py   # Week 1 tests, all offline in demo mode
  test_week2.py      # citation tracking, Fact-Checker, Writer tests
```

## Configuration

Copy `.env.example` to `.env` and fill it in. Demo mode needs none of
this.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Real model research; without it, demo mode is used |
| `OPENAI_MODEL` | Model for real research (default: `gpt-4o-mini`) |

## Roadmap

- **Week 1 — done:** scaffold, Planner + Researcher agents, search
  abstraction with demo mode, CLI, sourced outline, tests green.
- **Week 2 — done:** Fact-Checker agent + citation tracking, source
  dedupe and ranking, Writer agent producing the full Markdown report
  with a consolidated sources section, tests green (34 tests).
- **Week 3:** FastAPI endpoint (`POST /research`) with progress
  reporting, error handling and retries on the search tool, fuller test
  coverage, usage docs.
- **Week 4:** evaluation pass — LLM-as-a-judge scoring on sample
  questions (with a demo-mode fallback), README polish with a real
  example report in `examples/`, final test pass.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
```
