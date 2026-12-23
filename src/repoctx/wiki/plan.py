"""Works out how much a wiki costs before anything runs.

The planner goes through the same rounds as the real build. It counts every prompt with the
model's own tokenizer and answers with filler as long as an answer can be, so the prompts of later
rounds aren't underestimated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from repoctx.config import ThroughputAssumptions, WikiConfig
from repoctx.wiki.build import Answers
from repoctx.wiki.prompts import Prompt
from repoctx.wiki.source import Count

TEMPLATE_TOKENS = 20
MAX_CALL_SECONDS = 1200  # expected; a round that takes longer is sent in several calls
MIN_TIMEOUT_S = 900
TIMEOUT_FACTOR = 3  # how much slower than expected a call may be before it is stopped


def load_counter(cfg: WikiConfig) -> Count:
    """Counts tokens like the model does. Downloads only the tokenizer, once."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    where = {"repo_id": cfg.model_id, "filename": "tokenizer.json", "revision": cfg.revision}
    try:  # once downloaded, don't contact Hugging Face again
        path = hf_hub_download(**where, local_files_only=True)
    except OSError:
        path = hf_hub_download(**where)
    tokenizer = Tokenizer.from_file(path)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass
class Round:
    prompts: int = 0
    saved: int = 0  # already answered in an earlier build
    tokens_in: int = 0
    tokens_out: int = 0  # at most
    seconds: float = 0.0
    calls: list[float] = field(default_factory=list)  # expected seconds of each


def _seconds(p: Prompt, count: Count, t: ThroughputAssumptions) -> tuple[int, float]:
    tokens = count(p.system) + count(p.user) + TEMPLATE_TOKENS
    return tokens, tokens / t.prefill_tokens_per_s + p.max_tokens / t.decode_tokens_per_s


def calls(prompts: list[Prompt], count: Count, t: ThroughputAssumptions) -> list[list[Prompt]]:
    """The prompts of one round, split so that no call is expected to take too long."""
    out: list[list[Prompt]] = []
    used = 0.0
    for p in prompts:
        _, seconds = _seconds(p, count, t)
        if not out or used + seconds > MAX_CALL_SECONDS:
            out.append([])
            used = 0.0
        out[-1].append(p)
        used += seconds
    return out


class Planner:
    """Stands in for the model."""

    def __init__(self, count: Count, answers: Answers, t: ThroughputAssumptions):
        self.count, self.answers, self.t = count, answers, t
        self.rounds: list[Round] = []

    def __call__(self, prompts: list[Prompt]) -> dict[str, str]:
        out = self.answers.get(prompts)
        todo = [p for p in prompts if p.id not in out]
        r = Round(len(todo), len(out))
        for call in calls(todo, self.count, self.t):
            sizes = [_seconds(p, self.count, self.t) for p in call]
            r.tokens_in += sum(tokens for tokens, _ in sizes)
            r.tokens_out += sum(p.max_tokens for p in call)
            r.calls.append(sum(s for _, s in sizes))
        r.seconds = sum(r.calls)
        self.rounds.append(r)
        for p in todo:
            out[p.id] = "\n".join([p.sample] * max(1, p.max_tokens // self.count(p.sample + "\n")))
        return out

    @property
    def calls(self) -> int:
        return sum(len(r.calls) for r in self.rounds)

    @property
    def seconds(self) -> float:
        return self.t.startup_seconds + sum(r.seconds for r in self.rounds)

    @property
    def timeout(self) -> int:
        """Time limit for each call, in whole minutes."""
        longest = max((s for r in self.rounds for s in r.calls), default=0.0)
        return max(MIN_TIMEOUT_S, math.ceil(longest * TIMEOUT_FACTOR / 60) * 60)
