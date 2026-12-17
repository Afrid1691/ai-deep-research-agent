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
model through **LangChain**, and the whole thing is available as a CLI
and as a **FastAPI** service with streamed progress reporting.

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
[examples/expected_report.md](examples/expected_report.md). A second
worked example — hybrid search, generated in demo mode — is in
[examples/example_report.md](examples/example_report.md), and the
Week 1 sourced outline is still in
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
    C --> F["Fact-Checker<br/>verify claims, drop ungrounded"]
    D --> F
    E --> F
    F --> G["Writer<br/>full report + Sources"]
```

The search tool is an abstraction (`deep_research_agent/search.py`):
the pipeline only ever calls `search(query, max_results)`, so a new
source — Tavily, Serper, an internal index — plugs in without touching
the agents. The demo corpus scores sources by keyword overlap and is
fully deterministic. Live search is wrapped in a retry layer:
transient failures (timeouts, connection errors, HTTP 429/5xx) are
retried with exponential backoff, permanent failures (other HTTP 4xx)
are not, and a sub-question whose search still fails after retries is
reported honestly in the findings instead of sinking the whole run.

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

### API (FastAPI)

```bash
uvicorn deep_research_agent.api:app --port 8000
# or: python -m deep_research_agent.api
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Liveness check (`{"status": "ok", ...}`) |
| `POST /research` | Run the pipeline; returns the Markdown report, consolidated sources, sub-questions, and per-agent progress events |
| `POST /research/stream` | Same run streamed as newline-delimited JSON — one progress event as each agent finishes (planner → researchers → fact-checker → writer), then a final `done` event with the full result |
| `GET /docs` | Interactive OpenAPI docs |

```bash
# Full report as JSON (demo mode, no API key needed)
curl -s -X POST localhost:8000/research \
  -H 'content-type: application/json' \
  -d '{"question": "What is hybrid search?", "demo": true}'

# Watch progress live, one event per agent
curl -sN -X POST localhost:8000/research/stream \
  -H 'content-type: application/json' \
  -d '{"question": "What is hybrid search?", "demo": true}'
```

Request body: `question` (required), `demo` (default `false`; demo
mode is also the automatic fallback when `OPENAI_API_KEY` is unset),
`max_results` (1–10, default 5). Invalid bodies return `422`; search
or model failures after retries return `502` on `POST /research`, and
arrive as a final `{"stage": "error", ...}` line on the stream (the
HTTP status is already `200` once streaming starts).

## Evaluation (LLM-as-a-judge)

Reports are scored, not just produced. The evaluation pass runs the
pipeline on five sample questions (multi-agent coordination, hybrid
search, RAG grounding, LLM-as-a-judge reliability, FastAPI serving)
and has a judge model grade each report 1–5 on **relevance**,
**grounding** (claims backed by citations), **coverage**, and
**coherence**, with a short rationale:

```bash
python -m deep_research_agent.evaluation --demo
python -m deep_research_agent.evaluation --demo --output scorecard.md
python -m deep_research_agent.evaluation --json   # real judge, needs OPENAI_API_KEY
```

In demo mode the judge is the same rule-based stand-in as the rest of
the pipeline — it scores the rubric from citation density/validity,
section structure, and question-term overlap, so the scorecard is
deterministic and runs offline. With a key set, the real model judges
live-search reports instead. The current demo scorecard (average
4.75/5; coverage is the weakest criterion at 4.00, since reports have
three content sections) is committed at
[examples/evaluation_results.md](examples/evaluation_results.md) —
regenerate it with the command above rather than editing it by hand.

## Project layout

```
deep_research_agent/
  __init__.py        # run_research / iter_research entry points
  __main__.py        # python -m deep_research_agent
  agents.py          # Planner, Researcher, Fact-Checker + Writer agents
  api.py             # FastAPI service: /health, /research, /research/stream
  citations.py       # source dedupe, ranking, citation renumbering
  cli.py             # command line entry point
  demo_llm.py        # rule-based stand-in chat model (+ demo judge)
  evaluation.py      # LLM-as-a-judge scoring over sample questions
  graph.py           # LangGraph pipeline + progress events (iter_research)
  prompts.py         # agent prompt templates
  search.py          # search abstraction + demo corpus + DuckDuckGo + retries
examples/
  sample_question.txt
  expected_outline.md   # Week 1 outline for the sample question
  expected_report.md    # Week 2 report for the sample question
  example_report.md     # worked example: hybrid search (demo mode)
  evaluation_results.md # LLM-as-a-judge scorecard (demo mode)
tests/
  test_research.py   # Week 1 tests, all offline in demo mode
  test_week2.py      # citation tracking, Fact-Checker, Writer tests
  test_week3.py      # FastAPI endpoints, streaming, search retries
  test_week4.py      # judge parsing, demo judge, evaluation scorecard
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
- **Week 3 — done:** FastAPI service (`POST /research` plus a streamed
  `POST /research/stream` with per-agent progress events), search
  retries with exponential backoff and graceful degradation, fuller
  test coverage (63 tests), API usage docs.
- **Week 4 — done:** evaluation pass — LLM-as-a-judge scoring
  (relevance/grounding/coverage/coherence) over five sample
  questions with a deterministic demo-mode judge fallback, a worked
  example report and committed scorecard in `examples/`, README
  polish, final test pass (79 tests).
- **Finish (Dec 24):** final verification — full suite green, demo
  end to end, README complete — and the completion report.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
```
