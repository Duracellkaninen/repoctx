"""Splits identifiers into words, so `retry backoff` finds `retryBackoffMs`."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

IDENTIFIER_RE = re.compile(r"[^\W\d]\w*")
_WORD_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])"  # HTTP in HTTPResponse
    r"|[A-Z]?[a-z]+"  # Response, parse
    r"|[A-Z]+"  # URL
    r"|\d+"
    r"|[^\W\d_a-zA-Z]+"  # letters outside a-z
)


def split_identifier(name: str) -> list[str]:
    """parseHTTPResponse -> parse http response; retry_backoff_ms -> retry backoff ms"""
    return [w.lower() for w in _WORD_RE.findall(name)]


def path_terms(path: str) -> list[str]:
    p = PurePosixPath(path)
    return [w for part in (*p.parts[:-1], p.stem) for w in split_identifier(part)]


def terms_for(text: str, path: str) -> str:
    """The FTS `terms` column: the words inside compound identifiers, plus the path's words."""
    words = path_terms(path)
    for m in IDENTIFIER_RE.finditer(text):
        parts = split_identifier(m.group())
        if len(parts) > 1:
            words += parts
    return " ".join(words)
