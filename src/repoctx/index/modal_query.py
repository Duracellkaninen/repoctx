"""Keeps an embedding model ready on a Modal GPU, for models too big to run on this computer.

Run it through `repoctx embed-server` (which estimates the cost, checks the budget and logs the
job). Only search questions are sent; the model weights are the only thing stored on Modal.
"""

# No `from __future__ import annotations` here: Modal reads the types of the class parameters.
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import modal

from repoctx.index import modal_embed as me

IDLE_S = 900  # the GPU stops after this long without a question, whatever happens here
EXPECTED_STARTUP_S = 180

app = modal.App("repoctx-query")


@app.cls(
    image=me.image,
    gpu=me.GPUS,
    cpu=me.CPU_CORES,
    memory=me.MEMORY_MIB,
    timeout=60,
    startup_timeout=me.STARTUP_TIMEOUT_S,
    scaledown_window=IDLE_S,
    max_containers=1,
    volumes={me.WEIGHTS_DIR: me.weights},
)
class QueryModel:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        from repoctx.index import encoder

        self.model: Any = encoder.load_model(self.model_id, self.revision, "cuda")

    @modal.method()
    def encode(self, prompt: str) -> bytes:
        from repoctx.index import encoder

        [(_, [vector])] = encoder.encode(self.model, [prompt], max_texts=1, max_chars=1)
        return vector


def max_seconds(minutes: int) -> int:
    """The longest the GPU can be on: also if this computer goes offline at the last moment."""
    return me.STARTUP_TIMEOUT_S + minutes * 60 + IDLE_S


@contextmanager
def running(model_id: str, revision: str) -> Iterator[Callable[[str], bytes]]:
    """An ephemeral app: it stops with this process, and nothing stays deployed."""
    with app.run():
        yield QueryModel(model_id=model_id, revision=revision).encode.remote
