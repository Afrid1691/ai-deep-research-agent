"""Citation tracking: dedupe, rank and renumber sources across findings.

Each Researcher cites sources by a number that is local to its own
sub-question, so the same source can appear under different numbers in
different findings. Before the Fact-Checker and Writer see the findings,
this module consolidates every cited source into one ranked list:

- **Dedupe** — sources with the same normalised URL are one source,
  keeping the first title and snippet seen.
- **Rank** — a source cited by more sub-questions ranks higher; ties are
  broken by keyword overlap with the research question, then by first
  appearance, so the order is fully deterministic.
- **Renumber** — every note's citation is rewritten to the source's
  position in the consolidated list, so one ``[n]`` means the same source
  everywhere in the report.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse, urlunparse

from .search import Source

_STOPWORDS = frozenset(
    "how do does did what is are was were why when where which who whom "
    "the a an and or for with of to in on at by from as can could should "
    "would i you we they he she it this that these those there here about "
    "into over under between through after before than then so such more "
    "most other some any no not only own same too very just also".split()
)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def normalize_url(url: str) -> str:
    """Normalise a URL for dedupe: lower scheme/host, drop ``www.`` and
    fragments, drop a trailing slash on the path."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((
        parsed.scheme.lower(),
        host,
        path,
        "",  # params
        parsed.query,
        "",  # fragment
    ))


def consolidate_sources(
    findings: list[dict[str, Any]],
    question: str = "",
) -> tuple[list[Source], dict[tuple[int, int], int]]:
    """Merge the sources cited across ``findings`` into one ranked list.

    Returns ``(sources, remap)`` where ``sources`` is the deduplicated
    list in ranked order and ``remap`` maps ``(finding_index,
    local_citation)`` to the source's 1-based number in that list. Notes
    whose local citation does not resolve to a source are left out of
    the map.
    """
    question_words = _content_words(question)
    first_seen: dict[str, int] = {}
    merged: list[dict[str, Any]] = []
    remap: dict[tuple[int, int], int] = {}
    seen_order = 0

    for finding_idx, finding in enumerate(findings):
        local_sources = finding.get("sources", [])
        for note in finding.get("notes", []):
            citation = note.get("citation")
            if not isinstance(citation, int):
                continue
            if not 1 <= citation <= len(local_sources):
                continue
            source = local_sources[citation - 1]
            key = normalize_url(source["url"])
            if key not in first_seen:
                first_seen[key] = seen_order
                seen_order += 1
                merged.append({
                    "title": source["title"],
                    "url": source["url"],
                    "snippet": source["snippet"],
                    "cited_by": set(),
                })
            merged[first_seen[key]]["cited_by"].add(finding_idx)
    # Sources that were returned by a search but never cited by any note
    # are not part of the report's citation list.
    for entry in merged:
        entry["overlap"] = len(
            question_words
            & _content_words(f"{entry['title']} {entry['snippet']}"))
    merged.sort(key=lambda e: (
        -len(e["cited_by"]),
        -e["overlap"],
        first_seen[normalize_url(e["url"])],
    ))
    sources: list[Source] = [
        {"title": e["title"], "url": e["url"], "snippet": e["snippet"]}
        for e in merged
    ]
    number_of = {
        normalize_url(source["url"]): num
        for num, source in enumerate(sources, start=1)
    }
    for finding_idx, finding in enumerate(findings):
        local_sources = finding.get("sources", [])
        for note in finding.get("notes", []):
            citation = note.get("citation")
            if not isinstance(citation, int):
                continue
            if not 1 <= citation <= len(local_sources):
                continue
            key = normalize_url(local_sources[citation - 1]["url"])
            remap[(finding_idx, citation)] = number_of[key]
    return sources, remap


def remap_citations(
    findings: list[dict[str, Any]],
    remap: dict[tuple[int, int], int],
) -> list[dict[str, Any]]:
    """Return copies of ``findings`` with note citations rewritten to the
    consolidated numbering. Notes whose citation cannot be remapped are
    dropped: a note without a resolvable source cannot be cited."""
    rewritten: list[dict[str, Any]] = []
    for finding_idx, finding in enumerate(findings):
        notes: list[dict[str, Any]] = []
        for note in finding.get("notes", []):
            citation = note.get("citation")
            global_citation = remap.get((finding_idx, citation))
            if global_citation is None:
                continue
            notes.append({**note, "citation": global_citation})
        rewritten.append({**finding, "notes": notes})
    return rewritten
