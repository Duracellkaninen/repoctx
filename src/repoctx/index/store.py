"""One SQLite file per repo: files, chunks, definitions, identifier counts and an FTS5 index.

The index of the working tree is `index.sqlite`. An index of a fixed commit (used by the eval) is
`index-<commit>.sqlite` next to it, so the two never mix.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from repoctx import privacy
from repoctx.config import RepoConfig
from repoctx.index.chunker import CHUNKER_VERSION, ParsedFile, parse_file
from repoctx.index.embed import embed_hash
from repoctx.index.terms import split_identifier, terms_for
from repoctx.index.walker import Entry, Source, content_skip_reason, is_test_path

SCHEMA_VERSION = 2
_MIN_SQLITE = (3, 43)  # contentless FTS tables with deletes

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER,
    lines INTEGER NOT NULL,
    is_test INTEGER NOT NULL,
    skipped TEXT               -- why its content isn't indexed (generated, binary, ...)
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    symbol TEXT,
    kind TEXT NOT NULL,
    part INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    embed_hash TEXT NOT NULL,  -- finds its vector in embeddings.sqlite
    text TEXT NOT NULL
);
CREATE INDEX chunks_file ON chunks(file_id);
CREATE INDEX chunks_embed ON chunks(embed_hash, file_id);
CREATE TABLE definitions (
    name TEXT NOT NULL,
    qualified TEXT NOT NULL,
    kind TEXT NOT NULL,
    line INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE INDEX definitions_name ON definitions(name);
CREATE INDEX definitions_chunk ON definitions(chunk_id);
CREATE TABLE identifiers (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    count INTEGER NOT NULL
);
CREATE INDEX identifiers_file ON identifiers(file_id);
CREATE INDEX identifiers_name ON identifiers(name);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text, terms, symbol, path,
    content='', contentless_delete=1, tokenize='porter unicode61'
);
"""


class IndexUnavailable(RuntimeError):
    """The index is missing or can't be used."""


@dataclass
class IndexStats:
    mode: str  # full | update
    commit: str
    files: int = 0
    chunks: int = 0
    parsed: int = 0  # files read and split in this run
    removed: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    seconds: float = 0.0


def index_path(repo: RepoConfig, data_dir: Path, commit: str | None = None) -> Path:
    name = f"index-{commit[:12]}.sqlite" if commit else "index.sqlite"
    return privacy.repo_data_dir(repo, data_dir) / name


def _connect(path: Path) -> sqlite3.Connection:
    if sqlite3.sqlite_version_info < _MIN_SQLITE:
        raise IndexUnavailable(
            f"SQLite {sqlite3.sqlite_version} is too old; 3.43 or newer is needed"
        )
    con = sqlite3.connect(path, isolation_level=None, timeout=30)
    con.execute("PRAGMA foreign_keys = ON")
    return con


@contextmanager
def open_index(path: Path) -> Iterator[sqlite3.Connection]:
    """Open an existing index for reading."""
    if not path.exists():
        raise IndexUnavailable("no index yet; run `repoctx index` first")
    con = _connect(path)
    try:
        con.execute("PRAGMA query_only = ON")
        if not _is_current(con):
            raise IndexUnavailable(
                "this index was made by another version; run `repoctx index` again"
            )
        yield con
    finally:
        con.close()


def meta(con: sqlite3.Connection) -> dict[str, str]:
    try:
        return dict(con.execute("SELECT key, value FROM meta"))
    except sqlite3.OperationalError:
        return {}


def _is_current(con: sqlite3.Connection) -> bool:
    m = meta(con)
    return m.get("schema") == str(SCHEMA_VERSION) and m.get("chunker") == str(CHUNKER_VERSION)


def build_index(repo: RepoConfig, path: Path, *, commit: str | None, full: bool) -> IndexStats:
    """Create or refresh an index in one transaction, so readers never see half of it.

    Unless `full`, files whose size and modification time (or, failing that, content) are the same
    as last time aren't parsed again.
    """
    started = time.monotonic()
    source = Source(repo.path, repo.languages, commit)
    listing = source.list()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = _connect(path)
    try:
        con.execute("PRAGMA journal_mode = WAL")
        languages = ",".join(sorted(repo.languages))
        full = full or not _is_current(con) or meta(con).get("languages") != languages
        con.execute("BEGIN IMMEDIATE")
        try:
            if full:
                _reset(con)
            stats = IndexStats("full" if full else "update", source.commit)
            stats.skipped.update(listing.skipped)
            _sync_files(con, source, listing.entries, stats)
            info = {
                "schema": SCHEMA_VERSION,
                "chunker": CHUNKER_VERSION,
                "indexed_commit": source.commit,
                "source": "commit" if source.at_commit else "working tree",
                "languages": languages,
                "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            con.executemany(
                "INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in info.items()]
            )
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        skipped = con.execute(
            "SELECT skipped, count(*) FROM files WHERE skipped IS NOT NULL GROUP BY 1"
        )
        stats.skipped.update(dict(skipped))
        stats.files = con.execute("SELECT count(*) FROM files WHERE skipped IS NULL").fetchone()[0]
        stats.chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if full:
            con.execute("VACUUM")
    finally:
        con.close()
    stats.seconds = time.monotonic() - started
    return stats


def _reset(con: sqlite3.Connection) -> None:
    for name in ("chunks_fts", "identifiers", "definitions", "chunks", "files", "meta"):
        con.execute(f"DROP TABLE IF EXISTS {name}")
    for statement in _SCHEMA.split(";\n"):
        if statement.strip():
            con.execute(statement)


def _sync_files(
    con: sqlite3.Connection, source: Source, entries: list[Entry], stats: IndexStats
) -> None:
    known = {
        p: (i, sha, size, mtime)
        for i, p, sha, size, mtime in con.execute(
            "SELECT id, path, sha256, size, mtime_ns FROM files"
        )
    }
    to_read = []
    for e in entries:
        old = known.get(e.path)
        if old and e.mtime_ns is not None and old[2:] == (e.size, e.mtime_ns):
            continue
        to_read.append(e)
    current = {e.path for e in entries}
    for path, (file_id, *_) in known.items():
        if path not in current:
            _delete_file(con, file_id)
            stats.removed += 1
    for e, data in source.read(to_read):
        sha = hashlib.sha256(data).hexdigest()
        old = known.get(e.path)
        if old and old[1] == sha:  # touched, not changed
            con.execute(
                "UPDATE files SET size = ?, mtime_ns = ? WHERE id = ?", (e.size, e.mtime_ns, old[0])
            )
            continue
        if old:
            _delete_file(con, old[0])
        _add_file(con, e, sha, data)
        stats.parsed += 1


def _delete_file(con: sqlite3.Connection, file_id: int) -> None:
    con.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)",
        (file_id,),
    )
    con.execute("DELETE FROM files WHERE id = ?", (file_id,))  # the rest follows by cascade


def _add_file(con: sqlite3.Connection, e: Entry, sha: str, data: bytes) -> None:
    skipped = content_skip_reason(data)
    parsed = ParsedFile() if skipped else parse_file(data, e.grammar)
    file_id = con.execute(
        "INSERT INTO files (path, language, sha256, size, mtime_ns, lines, is_test, skipped)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (e.path, e.language, sha, e.size, e.mtime_ns, parsed.lines, is_test_path(e.path), skipped),
    ).lastrowid
    for c in parsed.chunks:
        chunk_id = con.execute(
            "INSERT INTO chunks (file_id, start_line, end_line, symbol, kind, part, content_hash,"
            " embed_hash, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                file_id,
                c.start_line,
                c.end_line,
                c.symbol,
                c.kind,
                c.part,
                c.content_hash,
                embed_hash(e.path, c.symbol, c.text),
                c.text,
            ),
        ).lastrowid
        con.executemany(
            "INSERT INTO definitions VALUES (?, ?, ?, ?, ?)",
            [(d.name, d.qualified, d.kind, d.line, chunk_id) for d in c.definitions],
        )
        names = {d.qualified for d in c.definitions} | ({c.symbol} if c.symbol else set())
        words = [w for n in sorted(names) for w in (n, *split_identifier(n))]
        con.execute(
            "INSERT INTO chunks_fts (rowid, text, terms, symbol, path) VALUES (?, ?, ?, ?, ?)",
            (chunk_id, c.text, terms_for(c.text, e.path), " ".join(words), e.path),
        )
    con.executemany(
        "INSERT INTO identifiers VALUES (?, ?, ?)",
        [(file_id, name, n) for name, n in parsed.identifiers.items()],
    )
