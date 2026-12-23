"""Embeds texts on a Modal GPU.

Run it through `repoctx embed --where modal` (which estimates the cost, checks the budget and logs
the job), never with `modal run` directly. The texts go in as the function's argument and the
vectors come back as its result; only the model weights are stored on Modal.
"""

from __future__ import annotations

from collections.abc import Iterator

import modal

GPUS = ["L4", "A10"]  # whichever is free first; L4s can be scarce
PRICED_AS = "A10"  # the more expensive one, so estimates and the budget check stay on the safe side
CPU_CORES = 2.0
MEMORY_MIB = 8192
# One call does the whole job, so these two limits bound what it can cost. If time runs out, the
# vectors received so far are kept and the next run continues from there.
TIMEOUT_S = 1800
STARTUP_TIMEOUT_S = 600
EXPECTED_STARTUP_S = 120  # container start and loading the model (the first run downloads it)
EXPECTED_CHARS_PER_S = 12_000  # deliberately low
MAX_TEXTS = 128
MAX_CHARS = 40_000  # leaves room for models of up to about 4B parameters
WEIGHTS_DIR = "/weights"

app = modal.App("repoctx-embed")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0", "transformers==5.27.1", "sentence-transformers==6.3.0")
    .env({"HF_HUB_CACHE": WEIGHTS_DIR, "HF_HUB_DISABLE_TELEMETRY": "1"})
)
weights = modal.Volume.from_name("repoctx-model-weights", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPUS,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    timeout=TIMEOUT_S,
    startup_timeout=STARTUP_TIMEOUT_S,
    max_containers=1,
    volumes={WEIGHTS_DIR: weights},
)
def embed(
    model_id: str, revision: str, texts: list[str]
) -> Iterator[tuple[list[int], list[bytes]]]:
    from repoctx.index import encoder

    model = encoder.load_model(model_id, revision, "cuda")
    yield from encoder.encode(model, texts, max_texts=MAX_TEXTS, max_chars=MAX_CHARS)


def expected_seconds(texts: list[str]) -> float:
    return EXPECTED_STARTUP_S + sum(map(len, texts)) / EXPECTED_CHARS_PER_S


def run_remote(
    model_id: str, revision: str, texts: list[str]
) -> Iterator[tuple[list[int], list[bytes]]]:
    """Runs once in an ephemeral app; the app (and container) stops at the end."""
    with app.run():
        yield from embed.remote_gen(model_id, revision, texts)
