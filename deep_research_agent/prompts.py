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
