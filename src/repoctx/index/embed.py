"""Optional embeddings: one vector per chunk, in `embeddings.sqlite` next to the repo's indexes.

Vectors are stored by a hash of the text they were made from, not by chunk. So the working tree
and the indexes of fixed commits share them, unchanged code is never embedded twice, and a run
that was interrupted continues where it stopped.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

from repoctx import privacy
from repoctx.config import EmbedConfig, RepoConfig
from repoctx.index import encoder, query_server

Batches = Iterable[tuple[list[int], list[bytes]]]
LOCAL_MAX_CHARS = 24_000
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS embeddings (id INTEGER PRIMARY KEY, model TEXT NOT NULL,"
    " hash TEXT NOT NULL, vector BLOB NOT NULL, UNIQUE (model, hash))"
)


def embed_text(path: str, symbol: str | None, text: str) -> str:
    return f"{path}\n{symbol or ''}\n{text}"


def embed_hash(path: str, symbol: str | None, text: str) -> str:
    return hashlib.sha256(embed_text(path, symbol, text).encode()).hexdigest()


def model_key(cfg: EmbedConfig) -> str:
    return f"{cfg.model_id}@{cfg.revision}"


def vectors_path(repo: RepoConfig, data_dir: Path) -> Path:
    return privacy.repo_data_dir(repo, data_dir) / "embeddings.sqlite"


def loads_extensions() -> bool:
    return hasattr(sqlite3.Connection, "enable_load_extension")


@contextmanager
def with_vectors(con: sqlite3.Connection, path: Path) -> Iterator[None]:
    """Make the vectors available to an open index as `vec.embeddings`, with sqlite-vec loaded."""
    if not loads_extensions():
        raise encoder.EmbeddingsNotInstalled(
            f"embeddings need a Python that can load SQLite extensions; {encoder.INSTALL}"
        )
    with sqlite3.connect(path) as own:  # the index itself is open for reading only
        own.execute(_SCHEMA)
    own.close()
    con.enable_load_extension(True)
    try:
        sqlite_vec.load(con)
    finally:
        con.enable_load_extension(False)
    con.execute("ATTACH DATABASE ? AS vec", (str(path),))
    try:
        yield
    finally:
        con.execute("DETACH DATABASE vec")


def missing(con: sqlite3.Connection, model: str) -> dict[str, str]:
    """Hash -> text of everything in the index that has no vector yet."""
    rows = con.execute(
        "SELECT DISTINCT c.embed_hash, f.path, c.symbol, c.text FROM chunks c"
        " JOIN files f ON f.id = c.file_id"
        " LEFT JOIN vec.embeddings e ON e.model = ? AND e.hash = c.embed_hash"
        " WHERE e.hash IS NULL",
        (model,),
    )
    return {h: embed_text(path, symbol, text) for h, path, symbol, text in rows}


def count_missing(con: sqlite3.Connection, model: str) -> tuple[int, int]:
    """(chunks without a vector, all chunks)"""
    total, found = con.execute(
        "SELECT count(*), count(e.hash) FROM chunks c"
        " LEFT JOIN vec.embeddings e ON e.model = ? AND e.hash = c.embed_hash",
        (model,),
    ).fetchone()
    return total - found, total


def save(
    path: Path,
    model: str,
    hashes: list[str],
    results: Batches,
    on_progress: Callable[[int], None] = lambda n: None,
) -> int:
    """Store vectors as they come in, one transaction per batch. Returns how many were stored."""
    done = 0
    con = sqlite3.connect(path, isolation_level=None, timeout=30)
    try:
        for indexes, vectors in results:
            con.execute("BEGIN IMMEDIATE")
            con.executemany(
                "INSERT OR REPLACE INTO embeddings (model, hash, vector) VALUES (?, ?, ?)",
                [(model, hashes[i], v) for i, v in zip(indexes, vectors, strict=True)],
            )
            con.execute("COMMIT")
            done += len(indexes)
            on_progress(done)
    finally:
        con.close()
    return done


def encode_locally(cfg: EmbedConfig, texts: list[str]) -> Batches:
    from repoctx.index import encoder

    model = encoder.load_model(cfg.model_id, cfg.revision, "cpu")
    return encoder.encode(model, texts, max_texts=cfg.batch_size, max_chars=LOCAL_MAX_CHARS)


class QueryEncoder:
    """Embeds search queries: on the CPU, with a model that is loaded on first use and then kept, or
    by the embedding server at `query_url`."""

    def __init__(self, cfg: EmbedConfig):
        self.cfg = cfg
        self._model = None
        self._loading = threading.Lock()  # the MCP server runs searches at the same time

    def __call__(self, query: str) -> bytes:
        from repoctx.index import encoder

        prompt = self.cfg.query_prompt + query
        if self.cfg.query_url:
            return query_server.ask(self.cfg.query_url, model_key(self.cfg), prompt)
        with self._loading:
            if self._model is None:
                self._model = encoder.load_model(self.cfg.model_id, self.cfg.revision, "cpu")
        [(_, [vector])] = encoder.encode(self._model, [prompt], max_texts=1, max_chars=1)
        return vector
