"""Runs the wiki's prompts through a large open model on a Modal GPU, with vLLM.

Run it through `repoctx wiki build` (which estimates the cost, checks the budget and logs the
job), never with `modal run` directly. The prompts go in as the function's argument and the answers
come back as its result; only the model weights are stored on Modal.
"""

# No `from __future__ import annotations` here: Modal reads the types of the class parameters.
# This file is also loaded on Modal, where the rest of repoctx's packages aren't installed. So it
# imports nothing else from repoctx when it runs.

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import modal

if TYPE_CHECKING:
    from repoctx.config import WikiConfig
    from repoctx.wiki.prompts import Prompt

CPU_CORES = 4.0
MEMORY_MIB = 32768
STARTUP_TIMEOUT_S = 1200  # container start and loading the model
DOWNLOAD_TIMEOUT_S = 1800  # on a machine without GPU, so it costs next to nothing
IDLE_S = 60  # how long the container waits for the next round
WEIGHTS_DIR = "/weights"

app = modal.App("repoctx-wiki")
image = (
    # What vLLM 0.35 is built with. The compiler is needed for code it generates while starting.
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.35.0", "transformers==5.25.1")
    .env(
        {
            "HF_HUB_CACHE": WEIGHTS_DIR,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        }
    )
)
weights = modal.Volume.from_name("repoctx-model-weights", create_if_missing=True)


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    timeout=DOWNLOAD_TIMEOUT_S,
    max_containers=1,
    volumes={WEIGHTS_DIR: weights},
)
def download(model_id: str, revision: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(model_id, revision=revision)
    weights.commit()


@app.cls(
    image=image,
    gpu="L40S",
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    timeout=600,
    startup_timeout=STARTUP_TIMEOUT_S,
    scaledown_window=IDLE_S,
    max_containers=1,
    volumes={WEIGHTS_DIR: weights},
)
class Writer:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    max_model_len: int = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        import os
        import time

        os.environ["HF_HUB_OFFLINE"] = "1"  # everything is on the Volume by now
        from vllm import LLM

        t0 = time.monotonic()
        self.llm = LLM(
            model=self.model_id,
            revision=self.revision,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.92,
            max_num_seqs=64,
            language_model_only=True,  # leaves out the part that reads images
            seed=0,
        )
        self.load_seconds = time.monotonic() - t0

    @modal.method()
    def write(self, prompts: list[dict[str, Any]], temperature: float) -> dict[str, Any]:
        import time

        from vllm import SamplingParams

        t0 = time.monotonic()
        outputs = self.llm.chat(
            [p["messages"] for p in prompts],
            [
                SamplingParams(
                    temperature=temperature, top_p=0.8, top_k=20, max_tokens=p["max_tokens"]
                )
                for p in prompts
            ],
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        return {
            "answers": [
                {"text": o.outputs[0].text, "complete": o.outputs[0].finish_reason == "stop"}
                for o in outputs
            ],
            "tokens_in": sum(len(o.prompt_token_ids or []) for o in outputs),
            "tokens_out": sum(len(o.outputs[0].token_ids) for o in outputs),
            "seconds": time.monotonic() - t0,
            "load_seconds": self.load_seconds,
        }


@dataclass
class Measured:
    load_seconds: float = 0.0
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cut_off: int = 0  # answers that reached the length limit
    calls: list[dict[str, float]] = field(default_factory=list)


Ask = Callable[["list[Prompt]"], list[str]]


@contextmanager
def session(cfg: "WikiConfig", timeout: int, max_calls: int) -> Iterator[tuple[Ask, Measured]]:
    """Keeps one container running for all rounds; the app stops at the end.

    `timeout` limits each call and `max_calls` their number, which bounds what a session can cost.
    """
    measured = Measured()
    with app.run():
        download.remote(cfg.model_id, cfg.revision)
        writer = Writer.with_options(gpu=cfg.gpu, timeout=timeout)(
            model_id=cfg.model_id, revision=cfg.revision, max_model_len=cfg.max_model_len
        )

        def ask(prompts: "list[Prompt]") -> list[str]:
            if len(measured.calls) >= max_calls:
                raise RuntimeError("more calls than planned")
            sent = [{"messages": p.messages, "max_tokens": p.max_tokens} for p in prompts]
            r = writer.write.remote(sent, cfg.temperature)
            numbers = {k: r[k] for k in ("seconds", "tokens_in", "tokens_out")}
            measured.calls.append({"prompts": len(prompts), **numbers})
            measured.load_seconds = r["load_seconds"]
            measured.seconds += r["seconds"]
            measured.tokens_in += r["tokens_in"]
            measured.tokens_out += r["tokens_out"]
            texts = []
            for a in r["answers"]:
                text = a["text"].strip()
                if not a["complete"]:
                    measured.cut_off += 1
                    text = text.rpartition("\n")[0] or text  # without the half line at the end
                texts.append(text)
            return texts

        yield ask, measured
