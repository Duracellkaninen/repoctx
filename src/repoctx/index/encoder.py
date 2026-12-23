"""Turns text into vectors with an embedding model. The same code runs here and on Modal.

Needs the optional packages: `uv sync --extra embed`.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from typing import Any

MAX_TOKENS = 8192  # longer texts are cut; chunks are at most ~120 lines, so this is a safety net


class EmbeddingsNotInstalled(RuntimeError):
    pass


def installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def load_model(model_id: str, revision: str, device: str) -> Any:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging
    except ImportError as e:
        raise EmbeddingsNotInstalled(
            "embeddings need extra packages; run `uv sync --extra embed`"
        ) from e

    dtype = torch.float16 if device == "cuda" else torch.float32
    options = {"revision": revision, "device": device, "model_kwargs": {"dtype": dtype}}
    logging.disable_progress_bar()
    try:  # once downloaded, don't contact Hugging Face on every search
        model = SentenceTransformer(model_id, local_files_only=True, **options)
    except OSError:
        logging.enable_progress_bar()
        model = SentenceTransformer(model_id, **options)
    model.max_seq_length = MAX_TOKENS
    return model


def batches(texts: list[str], max_texts: int, max_chars: int) -> list[list[int]]:
    """Indexes of texts to encode together: similar lengths, so little is wasted on padding.

    The longest come first, so running out of memory happens right away or not at all.
    """
    out: list[list[int]] = []
    for i in sorted(range(len(texts)), key=lambda i: -len(texts[i])):
        longest = len(texts[out[-1][0]]) if out else 0
        if out and len(out[-1]) < max_texts and longest * (len(out[-1]) + 1) <= max_chars:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def encode(
    model: Any, texts: list[str], *, max_texts: int, max_chars: int
) -> Iterator[tuple[list[int], list[bytes]]]:
    """Yields (indexes into texts, their vectors as little-endian float32), batch by batch."""
    for batch in batches(texts, max_texts, max_chars):
        vectors = model.encode(
            [texts[i] for i in batch],
            batch_size=len(batch),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        yield batch, [v.astype("<f4").tobytes() for v in vectors]
