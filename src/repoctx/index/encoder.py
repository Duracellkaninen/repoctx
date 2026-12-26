"""Turns text into vectors with an embedding model. The same code runs here and on Modal.

Needs optional packages, see `INSTALL`.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

MAX_TOKENS = 8192  # longer texts are cut; chunks are at most ~120 lines, so this is a safety net


# Some Pythons, such as the one from python.org for macOS, can't load SQLite extensions. uv's can.
INSTALL = (
    'run `uv tool install --managed-python --python 3.12 "repoctx-search[embed]"`, '
    "or `uv sync --managed-python --extra embed` in a clone of repoctx"
)


class EmbeddingsNotInstalled(RuntimeError):
    pass


def installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def downloaded(model_id: str, revision: str) -> bool:
    """Whether all settings files of the model are here. After an interrupted download, some models
    would load with the wrong settings, without an error."""
    from huggingface_hub import try_to_load_from_cache

    def cached(name: str) -> str | None:
        path = try_to_load_from_cache(model_id, name, revision=revision)
        return path if isinstance(path, str) else None

    modules = cached("modules.json")
    if modules is None:
        return False
    parts = json.loads(Path(modules).read_text(encoding="utf-8"))
    # Parts without settings, such as Normalize, have no file; Pooling can't work without one.
    return all(
        cached(f"{part['path']}/config.json") for part in parts if part["type"].endswith("Pooling")
    )


def load_model(model_id: str, revision: str, device: str) -> Any:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging
    except ImportError as e:
        raise EmbeddingsNotInstalled(f"embeddings need extra packages; {INSTALL}") from e

    dtype = torch.float16 if device == "cuda" else torch.float32
    options = {"revision": revision, "device": device, "model_kwargs": {"dtype": dtype}}
    logging.disable_progress_bar()
    try:  # once downloaded, don't contact Hugging Face on every search
        if not downloaded(model_id, revision):
            raise FileNotFoundError(model_id)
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
