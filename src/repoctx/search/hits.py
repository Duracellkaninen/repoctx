from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    kind: str
    score: float  # higher is better; only comparable within one query and search mode
    text: str


def top(hits: Iterable[Hit], k: int, max_per_file: int) -> list[Hit]:
    """The first k hits, with at most `max_per_file` from the same file."""
    out: list[Hit] = []
    per_file: Counter[str] = Counter()
    for hit in hits:
        if len(out) == k:
            break
        if per_file[hit.path] < max_per_file:
            per_file[hit.path] += 1
            out.append(hit)
    return out
