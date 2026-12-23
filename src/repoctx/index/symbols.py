"""Looks up definitions by name, and counts roughly how often each one is used.

This is by name only, without types or imports. For exact references, use a language server.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolHit:
    path: str
    line: int
    qualified: str
    kind: str
    chunk_id: int


@dataclass(frozen=True)
class Usage:
    name: str
    references: int  # occurrences of the name, without its definitions
    files: int  # files that mention it
    definitions: int


def find_symbol(con: sqlite3.Connection, name: str, limit: int = 20) -> list[SymbolHit]:
    """Definitions called `name` (`match`), or `Class.name` (`Router.match`). Tests come last."""
    bare = name.rsplit(".", 1)[-1]
    rows = con.execute(
        "SELECT f.path, d.line, d.qualified, d.kind, d.chunk_id FROM definitions d"
        " JOIN chunks c ON c.id = d.chunk_id JOIN files f ON f.id = c.file_id"
        " WHERE d.name = ? AND (d.qualified = ? OR d.qualified LIKE '%.' || ? OR ? = d.name)"
        " ORDER BY f.is_test, f.path, d.line LIMIT ?",
        (bare, name, name, name, limit),
    )
    return [SymbolHit(*r) for r in rows]


def similar_names(con: sqlite3.Connection, name: str, limit: int = 10) -> list[str]:
    """Defined names that contain the last part of `name`, in any case; the shortest come first."""
    bare = name.rsplit(".", 1)[-1].lower()
    rows = con.execute(
        "SELECT DISTINCT qualified FROM definitions WHERE instr(lower(name), ?) > 0"
        " ORDER BY length(qualified), qualified LIMIT ?",
        (bare, limit),
    )
    return [q for (q,) in rows] if bare else []


def most_used(con: sqlite3.Connection, limit: int = 50) -> list[Usage]:
    """Defined names by how often non-test code mentions them."""
    rows = con.execute(
        """
        WITH defs AS (
            SELECT d.name, count(*) AS n FROM definitions d
            JOIN chunks c ON c.id = d.chunk_id JOIN files f ON f.id = c.file_id
            WHERE NOT f.is_test GROUP BY d.name
        )
        SELECT defs.name, sum(i.count) - defs.n AS refs, count(DISTINCT i.file_id), defs.n
        FROM defs JOIN identifiers i ON i.name = defs.name JOIN files f ON f.id = i.file_id
        WHERE NOT f.is_test GROUP BY defs.name ORDER BY refs DESC, defs.name LIMIT ?
        """,
        (limit,),
    )
    return [Usage(*r) for r in rows]
