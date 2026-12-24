"""Places that set a name from the query: `config["resume"] = False`, `opts.Resume = false`.

Search ranks code by how well it matches, so it can miss the one line that turns a setting off. This
finds such lines by exact name. No model is involved.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from repoctx.search.bm25 import STOPWORDS

MAX_PLACES = 6
MAX_PER_NAME = 3
MAX_CHUNKS = 3000  # per name, so a common word stays fast
MAX_LINE_CHARS = 120
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_COMMENT = ("#", "//", "*", "/*", '"""')


@dataclass(frozen=True)
class Place:
    path: str
    line: int
    symbol: str | None
    code: str


def _sets(name: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """A key (`x["name"] =`) and a field (`x.name =`) being set. A local variable doesn't count."""
    n = re.escape(name)
    set_to = r"\s*(?:[-+|&]|\|\||&&|\?\?)?=(?![=>])"
    return (
        re.compile(rf"""\[\s*["'`]{n}["'`]\s*\]{set_to}""", re.IGNORECASE),
        re.compile(rf"""\.{n}{set_to}""", re.IGNORECASE),
    )


def _lines(start: int, end: int, text: str) -> list[tuple[int, str]]:
    """The chunk's own lines with their numbers. A method's text can start with its class line; a
    class is shown without its methods, so its lines can't be numbered and are left out."""
    lines, own = text.split("\n"), end - start + 1
    return list(enumerate(lines[-own:], start)) if len(lines) >= own else []


def find(con: sqlite3.Connection, query: str, path_prefix: str = "") -> list[Place]:
    """Where names in the query are set outside tests, those set in the fewest places first."""
    per_name = []
    for name in dict.fromkeys(w.lower() for w in _WORD.findall(query)):
        if name in STOPWORDS:
            continue
        key, attr = _sets(name)
        rows = con.execute(
            "SELECT f.path, c.start_line, c.end_line, c.symbol, c.text FROM chunks c"
            " JOIN files f ON f.id = c.file_id WHERE NOT f.is_test AND c.id IN"
            " (SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT ?)"
            " ORDER BY f.path, c.start_line",
            (f'"{name}"', MAX_CHUNKS),
        )
        found: dict[tuple[str, int], tuple[int, Place]] = {}
        for path, start, end, symbol, text in rows:
            if not path.startswith(path_prefix) or not (key.search(text) or attr.search(text)):
                continue
            for number, line in _lines(start, end, text):
                code = line.strip()
                rank = 0 if key.search(code) else 1 if attr.search(code) else None
                if rank is not None and not code.startswith(_COMMENT):
                    place = Place(path, number, symbol, code[:MAX_LINE_CHARS])
                    found.setdefault((path, number), (rank, place))
        if found:
            per_name.append([p for _, p in sorted(found.values(), key=lambda x: x[0])])
    per_name.sort(key=len)
    places = [p for found in per_name for p in found[:MAX_PER_NAME]]
    return list(dict.fromkeys(places))[:MAX_PLACES]
