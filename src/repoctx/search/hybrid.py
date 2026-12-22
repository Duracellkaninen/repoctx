"""One entry point for all search modes, and Reciprocal Rank Fusion to combine them."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace

from repoctx.config import Config, RepoConfig, SearchConfig
from repoctx.index import embed, store
from repoctx.search import bm25, dense
from repoctx.search.hits import Hit, top

CANDIDATES = 100  # per search; further down the lists, a rank says little


def fuse(rankings: list[list[Hit]], rrf_k: int) -> list[Hit]:
    """Score = sum of 1 / (rrf_k + rank) over the rankings a chunk is in.

    Only ranks count, because BM25 scores and cosine similarities can't be compared.
    """
    scores: dict[int, float] = {}
    hits: dict[int, Hit] = {}
    for ranking in rankings:
        for n, hit in enumerate(ranking, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (rrf_k + n)
            hits.setdefault(hit.chunk_id, hit)
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [replace(hits[i], score=scores[i]) for i in order]


def search(
    con: sqlite3.Connection,
    query: str,
    k: int,
    cfg: SearchConfig,
    encode_query: Callable[[str], bytes] | None = None,
    model: str = "",
) -> list[Hit]:
    """Search one index. `dense` and `hybrid` need the vectors attached (`embed.with_vectors`)."""
    rankings = []
    if cfg.mode != "dense":
        rankings.append(bm25.rank(con, query, cfg))
    if cfg.mode != "bm25" and query.strip():
        if encode_query is None:
            raise ValueError(f"search mode {cfg.mode!r} needs an embedding model")
        rankings.append(dense.rank(con, encode_query(query), model, cfg))
    if cfg.mode == "hybrid":
        rankings = [fuse([r[:CANDIDATES] for r in rankings], cfg.rrf_k)]
    return top(rankings[0], k, cfg.max_per_file) if rankings else []


@dataclass(frozen=True)
class OpenSearch:
    run: Callable[[str, int], list[Hit]]  # (query, k) -> hits
    without_vector: int  # chunks that only BM25 can find, because they aren't embedded yet


@contextmanager
def open_search(
    cfg: Config, repo: RepoConfig, encode_query: Callable[[str], bytes], commit: str | None = None
) -> Iterator[OpenSearch]:
    """Open a repo's index for searching in the configured mode."""
    with store.open_index(store.index_path(repo, cfg.data_dir, commit)) as con:
        if cfg.search.mode == "bm25":
            yield OpenSearch(lambda q, k: search(con, q, k, cfg.search), 0)
            return
        with embed.with_vectors(con, embed.vectors_path(repo, cfg.data_dir)):
            model = embed.model_key(cfg.embed)
            without, total = embed.count_missing(con, model)
            if total and without == total:
                raise store.IndexUnavailable("no embeddings yet; run `repoctx embed` first")
            yield OpenSearch(
                lambda q, k: search(con, q, k, cfg.search, encode_query, model), without
            )
