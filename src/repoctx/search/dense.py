"""Search by meaning: chunks whose vector points the same way as the query's (sqlite-vec).

This compares the query with every chunk, which takes about 0.05 s for 6,000 chunks, so there is no
approximate index to maintain.
"""

from __future__ import annotations

import sqlite3

from repoctx.config import SearchConfig
from repoctx.search.hits import Hit


def rank(
    con: sqlite3.Connection, vector: bytes, model: str, cfg: SearchConfig, path_prefix: str = ""
) -> list[Hit]:
    """All chunks that have a vector, best first. Needs `embed.with_vectors`."""
    rows = con.execute(
        """
        SELECT c.id, f.path, c.start_line, c.end_line, c.symbol, c.kind, m.score, c.text
        FROM (SELECT c.id, (1 - vec_distance_cosine(e.vector, ?))
                         * CASE WHEN f.is_test THEN ? ELSE 1.0 END AS score
              FROM vec.embeddings e
              CROSS JOIN chunks c ON c.embed_hash = e.hash  -- CROSS: read the vectors in order
              JOIN files f ON f.id = c.file_id
              WHERE e.model = ? AND substr(f.path, 1, length(?)) = ?
              ORDER BY score DESC, c.id LIMIT 1000) m
        JOIN chunks c ON c.id = m.id JOIN files f ON f.id = c.file_id
        ORDER BY m.score DESC, c.id
        """,
        (vector, cfg.dense_test_factor, model, path_prefix, path_prefix),
    )
    return [Hit(*r) for r in rows]
