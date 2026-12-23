"""BM25 search over one index (SQLite FTS5)."""

from __future__ import annotations

import re
import sqlite3

from repoctx.config import SearchConfig
from repoctx.index.terms import split_identifier
from repoctx.search.hits import Hit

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


def rank(
    con: sqlite3.Connection, query: str, cfg: SearchConfig, path_prefix: str = ""
) -> list[Hit]:
    """Chunks that contain at least one of the query's words, best first."""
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
        WHERE substr(f.path, 1, length(?)) = ?
        ORDER BY score DESC, c.id LIMIT 1000
        """,
        (
            *(cfg.test_factor, w.text, w.terms, w.symbol, w.path, fts_query(terms)),
            *(path_prefix, path_prefix),
        ),
    )
    return [Hit(*r) for r in rows]
