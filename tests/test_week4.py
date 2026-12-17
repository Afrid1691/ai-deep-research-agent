"""Week 4 tests: LLM-as-a-judge evaluation, demo judge, examples.

All offline: the judge is either a fake model returning canned JSON or
the rule-based demo judge.
"""

import json
import re
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from deep_research_agent import run_research
from deep_research_agent.agents import AgentError
from deep_research_agent.demo_llm import DemoChatModel
from deep_research_agent.evaluation import (
    CRITERIA,
    SAMPLE_QUESTIONS,
    judge_report,
    main as evaluation_main,
    render_evaluation_markdown,
    run_evaluation,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SOURCES = [{"title": "Hybrid search", "url": "https://example.com/hybrid"}]


def fake_judge(payload):
    return FakeListChatModel(responses=[json.dumps(payload)])


def test_judge_parses_scores_and_overall():
    llm = fake_judge({
        "scores": {"relevance": 5, "grounding": 4,
                   "coverage": 3, "coherence": 4},
        "rationale": "Strong citations, thin trade-offs.",
    })
    verdict = judge_report(llm, "What is hybrid search?",
                           "# Report\n\nHybrid search merges BM25. [1]",
                           SOURCES)
    assert verdict["scores"] == {"relevance": 5, "grounding": 4,
                                 "coverage": 3, "coherence": 4}
    assert verdict["overall"] == 4.0
    assert "thin trade-offs" in verdict["rationale"]


def test_judge_clamps_out_of_range_scores():
    llm = fake_judge({
        "scores": {"relevance": 9, "grounding": 0,
                   "coverage": 3.4, "coherence": 4},
        "rationale": "",
    })
    verdict = judge_report(llm, "Q?", "# Report", SOURCES)
    assert verdict["scores"]["relevance"] == 5
    assert verdict["scores"]["grounding"] == 1
    assert verdict["scores"]["coverage"] == 3


def test_judge_rejects_missing_criterion():
    llm = fake_judge({"scores": {"relevance": 5}, "rationale": ""})
    with pytest.raises(AgentError):
        judge_report(llm, "Q?", "# Report", SOURCES)


def test_judge_rejects_non_json_reply():
    llm = FakeListChatModel(responses=["looks great, 5 stars"])
    with pytest.raises(AgentError):
        judge_report(llm, "Q?", "# Report", SOURCES)


def test_judge_rejects_empty_inputs():
    with pytest.raises(ValueError):
        judge_report(DemoChatModel(), "  ", "# Report", SOURCES)
    with pytest.raises(ValueError):
        judge_report(DemoChatModel(), "Q?", "  ", SOURCES)


def test_demo_judge_scores_real_demo_report():
    run = run_research(SAMPLE_QUESTIONS[1], demo=True)
    verdict = judge_report(DemoChatModel(), SAMPLE_QUESTIONS[1],
                           run["report"], run["sources"])
    assert set(verdict["scores"]) == set(CRITERIA)
    assert all(1 <= s <= 5 for s in verdict["scores"].values())
    # Demo reports cite every claim and carry 3 sections + Sources.
    assert verdict["scores"]["grounding"] == 5
    assert verdict["scores"]["coverage"] == 4
    assert verdict["scores"]["coherence"] == 5
    assert "Demo judge" in verdict["rationale"]


def test_demo_judge_penalises_uncited_thin_report():
    verdict = judge_report(
        DemoChatModel(), "What is hybrid search?",
        "# Notes\n\nSome thoughts with no citations at all.", [])
    assert verdict["scores"]["grounding"] == 1
    assert verdict["scores"]["coverage"] == 1
    assert verdict["overall"] < 3


def test_demo_judge_is_deterministic():
    run = run_research(SAMPLE_QUESTIONS[0], demo=True)
    first = judge_report(DemoChatModel(), SAMPLE_QUESTIONS[0],
                         run["report"], run["sources"])
    second = judge_report(DemoChatModel(), SAMPLE_QUESTIONS[0],
                          run["report"], run["sources"])
    assert first == second


def test_sample_questions_cover_five_topics():
    assert len(SAMPLE_QUESTIONS) == 5
    assert len(set(SAMPLE_QUESTIONS)) == 5


def test_run_evaluation_demo_aggregates():
    evaluation = run_evaluation(demo=True, questions=SAMPLE_QUESTIONS[:2])
    assert evaluation["demo"] is True
    assert len(evaluation["results"]) == 2
    for result in evaluation["results"]:
        assert result["sources"] >= 1
        assert result["verified_claims"] >= 1
        assert 1 <= result["overall"] <= 5
    for criterion in (*CRITERIA, "overall"):
        expected = round(
            sum(r["scores"].get(criterion, r["overall"])
                for r in evaluation["results"]) / 2, 2)
        assert evaluation["averages"][criterion] == expected


def test_run_evaluation_rejects_no_questions():
    with pytest.raises(ValueError):
        run_evaluation(demo=True, questions=[])


def test_render_evaluation_markdown_scorecard():
    evaluation = run_evaluation(demo=True, questions=SAMPLE_QUESTIONS[:1])
    markdown = render_evaluation_markdown(evaluation)
    assert "# Evaluation results" in markdown
    assert SAMPLE_QUESTIONS[0] in markdown
    assert "**Average**" in markdown
    assert "demo mode (rule-based judge)" in markdown


def test_evaluation_cli_demo_writes_scorecard(tmp_path, capsys):
    output = tmp_path / "scorecard.md"
    assert evaluation_main(["--demo", "--output", str(output)]) == 0
    text = output.read_text(encoding="utf-8")
    for question in SAMPLE_QUESTIONS:
        assert question in text
    assert "demo mode" in capsys.readouterr().err


def test_evaluation_cli_json(capsys):
    assert evaluation_main(["--demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["demo"] is True
    assert len(payload["results"]) == len(SAMPLE_QUESTIONS)


def test_example_report_citations_resolve():
    report = (EXAMPLES / "example_report.md").read_text(encoding="utf-8")
    assert report.startswith("# Research Report")
    assert "## Sources" in report
    body, sources_section = report.split("## Sources", 1)
    listed = {int(n) for n in re.findall(r"^- \[(\d+)\]", sources_section,
                                         re.MULTILINE)}
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    assert listed and cited <= listed


def test_evaluation_results_example_matches_sample_set():
    text = (EXAMPLES / "evaluation_results.md").read_text(encoding="utf-8")
    for question in SAMPLE_QUESTIONS:
        assert question in text
    assert "**Average**" in text
