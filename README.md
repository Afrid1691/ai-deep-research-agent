# AI Deep Research Agent

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A team of AI agents that researches a question the way a real researcher
would: a Planner breaks the question into focused sub-questions,
Researcher agents gather sources for each one in parallel, and the
pipeline renders a sourced Markdown outline.

- **Planner** — splits the question into three covering sub-questions:
  background and key concepts, current approaches and tools, and
  trade-offs and best practices.
- **Researchers** — one per sub-question, running in parallel. Each
  searches for sources and writes short notes with citations.
- **Outline** — deterministic Markdown rendering: every note is tied to
  a numbered source with its URL, so nothing in the output is uncited.

The pipeline is orchestrated with **LangGraph**, the agents talk to the
model through **LangChain**, and the whole thing is available as a CLI.
A **FastAPI** service, a Fact-Checker agent, and a Writer agent that
produces the full report land in the coming weeks (see Roadmap).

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
output it produces is in
[examples/expected_outline.md](examples/expected_outline.md).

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
    C --> F["Outline<br/>Markdown with sources"]
    D --> F
    E --> F
```

The search tool is an abstraction (`deep_research_agent/search.py`):
the pipeline only ever calls `search(query, max_results)`, so a new
source — Tavily, Serper, an internal index — plugs in without touching
the agents. The demo corpus scores sources by keyword overlap and is
fully deterministic.

When a sub-question finds no sources, the outline says so plainly
instead of inventing an answer.

## Usage

```bash
# Sourced outline on stdout (demo mode)
python -m deep_research_agent "What is hybrid search?" --demo

# Real model + live web search (needs OPENAI_API_KEY)
python -m deep_research_agent "What is hybrid search?"

# Save the outline, or get the full result as JSON
python -m deep_research_agent "What is RAG?" --demo --output outline.md
python -m deep_research_agent "What is RAG?" --demo --json

# Fewer sources per sub-question
python -m deep_research_agent "What is RAG?" --demo --max-results 3
```

## Project layout

```
deep_research_agent/
  __init__.py        # run_research entry point
  __main__.py        # python -m deep_research_agent
  agents.py          # Planner + Researcher agents
  cli.py             # command line entry point
  demo_llm.py        # rule-based stand-in chat model
  graph.py           # LangGraph: planner -> researchers -> outline
  prompts.py         # agent prompt templates
  search.py          # search tool abstraction + demo corpus + DuckDuckGo
examples/
  sample_question.txt
  expected_outline.md
tests/
  test_research.py   # 17 tests, all offline in demo mode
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
- **Week 2:** Fact-Checker agent + citation tracking, source dedupe and
  ranking, Writer agent producing the full Markdown report with a
  sources section.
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
