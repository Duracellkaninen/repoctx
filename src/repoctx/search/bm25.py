"""BM25 search over one index (SQLite FTS5)."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass

from repoctx.config import SearchConfig
from repoctx.index.terms import split_identifier

# English words that carry no meaning in a question. They are rare in code, so BM25 would
# otherwise give them a high weight.
_STOPWORDS = """
a about after again all also an and any are aren as at be because been before being both but by
can cannot could couldn did didn do does doesn doing don each either else ever every exactly few
for from further get gets had has have having he her here hers his how i if in instead into is isn
it its itself just let like ll many may me might more most much must my need no nor not now of off
on once one only or other others our out over own per rather re really same say she should shouldn
since so some something still such than that the their them themselves then there these they this
those though through to together too under until up upon us use used uses using ve very want was
wasn way we well were what when where whether which while who whole whom whose why will with
within without won would wouldn yes yet you your
"""
STOPWORDS = frozenset(_STOPWORDS.split())
_TOKEN_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    kind: str
    score: float  # higher is better; only comparable within one query
    text: str


def query_terms(query: str) -> list[str]:
    """The words to look for: `parseBody` also searches for `parse` and `body`."""
    seen: dict[str, None] = {}
    for token in _TOKEN_RE.findall(query):
        for word in (token.lower(), *split_identifier(token)):
            if word not in STOPWORDS and (len(word) > 1 or word.isdigit()):
                seen.setdefault(word)
    return list(seen)


def fts_query(terms: list[str]) -> str:
    return " OR ".join(f'"{t}"' for t in terms)  # quoted, so nothing is read as FTS syntax


def search(con: sqlite3.Connection, query: str, k: int, cfg: SearchConfig) -> list[Hit]:
    terms = query_terms(query)
    if not terms:
        return []
    w = cfg.weights
    rows = con.execute(
        """
        SELECT c.id, f.path, c.start_line, c.end_line, c.symbol, c.kind,
               -m.score * CASE WHEN f.is_test THEN ? ELSE 1.0 END AS score, c.text
        FROM (SELECT rowid, bm25(chunks_fts, ?, ?, ?, ?) AS score
              FROM chunks_fts WHERE chunks_fts MATCH ?) m
        JOIN chunks c ON c.id = m.rowid JOIN files f ON f.id = c.file_id
        ORDER BY score DESC, c.id
        """,
        (cfg.test_factor, w.text, w.terms, w.symbol, w.path, fts_query(terms)),
    )
    hits: list[Hit] = []
    per_file: Counter[str] = Counter()
    for hit in (Hit(*r) for r in rows):
        if per_file[hit.path] < cfg.max_per_file:
            per_file[hit.path] += 1
            hits.append(hit)
            if len(hits) == k:
                break
    return hits
