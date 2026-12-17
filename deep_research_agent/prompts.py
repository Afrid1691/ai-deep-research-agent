"""Prompt templates for the research agents.

Each prompt carries a ``ROLE:`` marker on its first line. The demo model
reads that marker to decide which rule-based answer to give, and the real
model reads the same text as an ordinary instruction — so both models see
identical prompts and the pipeline behaves the same either way.
"""

PLANNER_PROMPT = """ROLE: planner
QUESTION:
{question}

Break the research question into 3 focused sub-questions that together cover it: background and key concepts, current approaches and tools, and trade-offs and best practices. Each sub-question should be answerable on its own from web sources.

Reply with JSON only, no other text:
{{"sub_questions": ["...", "...", "..."]}}
"""

RESEARCHER_PROMPT = """ROLE: researcher
SUB_QUESTION:
{sub_question}

SOURCES:
{sources_json}

For each source, write one short note (one or two sentences) capturing what that source says that answers the sub-question. Cite the source by its number in the list above (1-based).

Reply with JSON only, no other text:
{{"notes": [{{"point": "...", "citation": 1}}, ...]}}
"""

FACT_CHECKER_PROMPT = """ROLE: fact-checker
QUESTION:
{question}

FINDINGS:
{findings_json}

SOURCES:
{sources_json}

Each finding lists notes (claims) with a citation number into the SOURCES list above. For every note, decide whether the cited source actually supports the claim, using the source's snippet as the evidence:

- "supported" — the cited source's snippet backs the claim.
- "partially_supported" — the cited source backs part of the claim, or the claim goes a little beyond what the snippet says.
- "unsupported" — the cited source does not back the claim.

Also list, in "corroborated_by", the numbers of any OTHER sources whose snippets support the same claim (empty list if none). Give a one-sentence reason for each verdict. Return one check per note, in the same order as the notes appear.

Reply with JSON only, no other text:
{{"checks": [{{"point": "...", "citation": 1, "verdict": "supported", "corroborated_by": [2], "reason": "..."}}, ...]}}
"""

WRITER_PROMPT = """ROLE: writer
QUESTION:
{question}

FINDINGS:
{findings_json}

SOURCES:
{sources_json}

Write the final research report for the question above, using ONLY the verified notes in FINDINGS. Every claim in the report must come from a note, and every claim must carry its citation number in square brackets, e.g. [1], matching the SOURCES list above. Do not add facts that are not in the notes, and do not cite a source for a claim it does not support.

The report has a short title, a 2-3 sentence summary synthesising the findings, and one section per sub-question with one or two paragraphs each. If a sub-question has no verified notes, its section says plainly that no verified claims were found for it.

Reply with JSON only, no other text:
{{"title": "...", "summary": "...", "sections": [{{"heading": "...", "paragraphs": ["...", "..."]}}]}}
"""

JUDGE_PROMPT = """ROLE: judge
QUESTION:
{question}

REPORT:
{report}

SOURCES:
{sources_json}

You are evaluating the research report above as an impartial judge. Score it from 1 (poor) to 5 (excellent) on each criterion:

- "relevance" — does the report actually answer the question asked?
- "grounding" — are claims backed by citations into the SOURCES list, with no unsupported or invented facts?
- "coverage" — does it cover the background, current approaches, and trade-offs, or only one angle?
- "coherence" — is it well structured and readable, with a clear summary and sections?

Give a one-to-two sentence rationale naming the main strength and the main weakness.

Reply with JSON only, no other text:
{{"scores": {{"relevance": 4, "grounding": 5, "coverage": 3, "coherence": 4}}, "rationale": "..."}}
"""
