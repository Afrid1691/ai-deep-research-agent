"""Week 2 tests: citation tracking, Fact-Checker and Writer.

Covers source dedupe and ranking, citation renumbering, claim
verification (including dropping unsupported claims from the report),
and the full Markdown report with its consolidated Sources section.
Everything runs offline in demo mode.
"""

import re
from pathlib import Path

import pytest

from deep_research_agent.agents import check_claims, write_report
from deep_research_agent.citations import (
    consolidate_sources,
    normalize_url,
    remap_citations,
)
from deep_research_agent.demo_llm import DemoChatModel
from deep_research_agent.graph import render_report, run_research

SAMPLE_QUESTION = (
    Path(__file__).parent.parent / "examples" / "sample_question.txt"
).read_text(encoding="utf-8").strip()


def _finding(sub_question, sources, notes):
    return {"sub_question": sub_question, "sources": sources,
            "notes": notes}


def _source(title, url, snippet="Some snippet about agents and graphs."):
    return {"title": title, "url": url, "snippet": snippet}


# ---------------------------------------------------------------------------
# Citation tracking
# ---------------------------------------------------------------------------

def test_normalize_url_ignores_case_www_trailing_slash_and_fragment():
    assert normalize_url("https://WWW.Example.com/docs/") == \
        normalize_url("https://example.com/docs#section")
    assert normalize_url("https://example.com/docs") == \
        "https://example.com/docs"


def test_consolidate_dedupes_same_url_across_findings():
    findings = [
        _finding("Q1", [_source("A", "https://example.com/a")],
                 [{"point": "A says this.", "citation": 1}]),
        _finding("Q2", [_source("A again", "https://example.com/a/"),
                        _source("B", "https://example.com/b")],
                 [{"point": "A says that.", "citation": 1},
                  {"point": "B says this.", "citation": 2}]),
    ]
    sources, remap = consolidate_sources(findings, "agents graphs")
    assert len(sources) == 2
    assert sources[0]["url"] == "https://example.com/a"
    # The source cited by both sub-questions ranks first.
    assert remap[(0, 1)] == 1
    assert remap[(1, 1)] == 1
    assert remap[(1, 2)] == 2


def test_consolidate_ignores_uncited_sources():
    findings = [
        _finding("Q1",
                 [_source("Cited", "https://example.com/cited"),
                  _source("Uncited", "https://example.com/uncited")],
                 [{"point": "Cited says this.", "citation": 1}]),
    ]
    sources, _ = consolidate_sources(findings, "agents")
    assert [s["url"] for s in sources] == ["https://example.com/cited"]


def test_consolidate_ranks_by_question_overlap_on_ties():
    findings = [
        _finding("Q1",
                 [_source("LangGraph guide", "https://example.com/lg",
                          "LangGraph multi-agent graphs."),
                  _source("Cooking blog", "https://example.com/cook",
                          "Sourdough starter hydration.")],
                 [{"point": "LangGraph note.", "citation": 1},
                  {"point": "Cooking note.", "citation": 2}]),
    ]
    sources, _ = consolidate_sources(
        findings, "How do multi-agent systems coordinate with LangGraph?")
    assert sources[0]["url"] == "https://example.com/lg"


def test_remap_citations_drops_unresolvable_notes():
    findings = [
        _finding("Q1", [_source("A", "https://example.com/a")],
                 [{"point": "Good note.", "citation": 1},
                  {"point": "Bad note.", "citation": 9}]),
    ]
    _, remap = consolidate_sources(findings, "agents")
    rewritten = remap_citations(findings, remap)
    assert [n["point"] for n in rewritten[0]["notes"]] == ["Good note."]
    assert rewritten[0]["notes"][0]["citation"] == 1


# ---------------------------------------------------------------------------
# Fact-Checker
# ---------------------------------------------------------------------------

def test_fact_checker_supports_claims_grounded_in_snippets():
    sources = [_source(
        "LangGraph: Multi-Agent Workflows",
        "https://example.com/langgraph",
        "LangGraph orchestrates multiple agents as nodes in a graph, "
        "with shared state passed between them.")]
    findings = [_finding(
        "Background",
        sources,
        [{"point": "LangGraph orchestrates multiple agents as nodes in "
                   "a graph, with shared state passed between them.",
          "citation": 1}])]
    checked = check_claims(
        DemoChatModel(), "How do agents coordinate?", findings, sources)
    note = checked[0]["notes"][0]
    assert note["verdict"] == "supported"
    assert note["reason"]


def test_fact_checker_marks_ungrounded_claim_unsupported():
    sources = [_source(
        "LangGraph: Multi-Agent Workflows",
        "https://example.com/langgraph",
        "LangGraph orchestrates multiple agents as nodes in a graph.")]
    findings = [_finding(
        "Background",
        sources,
        [{"point": "Quantum entanglement powers the scheduler.",
          "citation": 1}])]
    checked = check_claims(
        DemoChatModel(), "How do agents coordinate?", findings, sources)
    assert checked[0]["notes"][0]["verdict"] == "unsupported"


def test_fact_checker_lists_corroborating_sources():
    sources = [
        _source("LangGraph guide", "https://example.com/lg",
                "LangGraph orchestrates multiple agents as nodes in a "
                "graph, with shared state passed between them."),
        _source("Supervisor pattern", "https://example.com/sup",
                "In the supervisor pattern agents hand work off, sharing "
                "state through the graph as nodes coordinate."),
    ]
    findings = [_finding(
        "Background",
        sources,
        [{"point": "LangGraph orchestrates multiple agents as nodes in "
                   "a graph, with shared state passed between them.",
          "citation": 1}])]
    checked = check_claims(
        DemoChatModel(), "How do agents coordinate?", findings, sources)
    note = checked[0]["notes"][0]
    assert note["verdict"] == "supported"
    assert 2 in note["corroborated_by"]


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def test_writer_excludes_unsupported_notes_from_report():
    sources = [_source(
        "LangGraph guide", "https://example.com/langgraph",
        "LangGraph orchestrates multiple agents as nodes in a graph.")]
    findings = [_finding(
        "Background: the question",
        sources,
        [{"point": "LangGraph orchestrates multiple agents as nodes in "
                   "a graph.",
          "citation": 1, "verdict": "supported",
          "corroborated_by": [], "reason": "backed by the snippet"},
         {"point": "Quantum entanglement powers the scheduler.",
          "citation": 1, "verdict": "unsupported",
          "corroborated_by": [], "reason": "no shared terms"}])]
    report = write_report(
        DemoChatModel(), "How do agents coordinate?", findings, sources)
    body = " ".join(
        p for s in report["sections"] for p in s["paragraphs"])
    assert "LangGraph orchestrates" in body
    assert "Quantum entanglement" not in body
    assert "[1]" in body


def test_writer_keeps_every_section_even_without_verified_notes():
    sources = [_source("A", "https://example.com/a", "Agents and graphs.")]
    findings = [_finding(
        "Background: the question",
        sources,
        [{"point": "Quantum entanglement powers the scheduler.",
          "citation": 1, "verdict": "unsupported",
          "corroborated_by": [], "reason": "no shared terms"}])]
    report = write_report(
        DemoChatModel(), "How do agents coordinate?", findings, sources)
    assert len(report["sections"]) == 1
    assert "No verified claims" in report["sections"][0]["paragraphs"][0]


def test_render_report_has_single_consolidated_sources_section():
    report = render_report(
        "Research Report — test",
        "A short summary.",
        [{"heading": "Background", "paragraphs": ["A claim [1] [2]."]}],
        [_source("A", "https://example.com/a"),
         _source("B", "https://example.com/b")],
    )
    assert report.count("## Sources") == 1
    assert "- [1] A — https://example.com/a" in report
    assert "- [2] B — https://example.com/b" in report
    assert report.rindex("## Sources") > report.index("A claim")


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result() -> dict:
    return run_research(SAMPLE_QUESTION, demo=True)


def test_report_is_the_full_markdown_report(result):
    report = result["report"]
    assert report.startswith("# Research Report — ")
    assert SAMPLE_QUESTION in report
    for sub_question in result["sub_questions"]:
        assert f"## {sub_question}" in report
    assert result["outline"] == report


def test_report_sources_are_deduplicated_and_ranked(result):
    sources = result["sources"]
    urls = [s["url"] for s in sources]
    assert len(urls) == len(set(urls)), "duplicate URL in consolidated sources"
    section = result["report"].split("## Sources", 1)[1]
    listed = re.findall(r"^- \[\d+\] .* — (\S+)$", section, re.MULTILINE)
    assert listed == urls
    # The most-cited source (LangGraph docs) ranks first.
    assert "langgraph" in urls[0]


def test_every_citation_in_the_report_resolves(result):
    report = result["report"]
    body, sources_section = report.split("## Sources", 1)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    listed = {int(n) for n in re.findall(r"^- \[(\d+)\]", sources_section,
                                         re.MULTILINE)}
    assert cited, "report body cites nothing"
    assert cited <= listed


def test_all_demo_notes_are_supported(result):
    for finding in result["checked_findings"]:
        for note in finding["notes"]:
            assert note["verdict"] == "supported", note
            assert 1 <= note["citation"] <= len(result["sources"])


def test_report_matches_golden_file(result):
    expected = (
        Path(__file__).parent.parent / "examples" / "expected_report.md"
    ).read_text(encoding="utf-8")
    assert result["report"] == expected


def test_cli_writes_report_file(tmp_path, capsys):
    from deep_research_agent.cli import main

    out = tmp_path / "report.md"
    assert main([SAMPLE_QUESTION, "--demo", "--output", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Research Report")
    assert "## Sources" in out.read_text(encoding="utf-8")
